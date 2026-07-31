#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Unit tests for hil_health.py — pure logic against a synthetic /proc, no hardware. A real
# wedge cannot be manufactured on demand, so the detectors are exercised against fabricated
# inputs. hil_health is stdlib-only on purpose, so all of this runs on a bare CI runner
# with nothing skipped. Run directly:
#   python3 test/hil/test/test_hil_health.py
import os
import signal
import sys
import threading
import time
import unittest
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

# the module under test lives in the parent dir (test/hil), not here
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hil_health

REAL_PROC = hil_health.PROC


def make_proc(root: Path, procs: dict, with_pid1: bool = True) -> None:
    """Build a synthetic /proc. `procs` maps pid -> (comm, state, cmdline); a None comm or
    cmdline omits that file. `with_pid1=False` simulates a restricted /proc (hidepid=2),
    where an empty scan must not be read as an all-clear."""
    for pid, (comm, state, cmdline) in procs.items():
        d = root / str(pid)
        d.mkdir()
        if comm is not None:
            (d / 'comm').write_text(comm + '\n')
        if cmdline is not None:
            (d / 'cmdline').write_bytes(cmdline)
        # field 2 is comm in parens; the state letter follows it. Deliberately use a comm
        # containing ')' so a naive split() would pick the wrong field.
        (d / 'stat').write_text(f'{pid} (we)ird) {state} 1 1 0 0 -1 0 0\n')
    if with_pid1 and 1 not in procs:
        d = root / '1'
        d.mkdir()
        (d / 'comm').write_text('systemd\n')
        (d / 'cmdline').write_bytes(b'/sbin/init\0')
        (d / 'stat').write_text('1 (systemd) S 0 1 0 0 -1 0 0\n')
    (root / 'not-a-pid').mkdir()


class ProcCase(unittest.TestCase):
    """Every subclass repoints hil_health.PROC at a temp tree; restore it so a later test
    cannot silently keep scanning a deleted directory."""

    def tearDown(self):
        hil_health.PROC = REAL_PROC


class HubWorkerDState(ProcCase):
    def scan(self, procs):
        with TemporaryDirectory() as td:
            root = Path(td)
            make_proc(root, procs)
            hil_health.PROC = root
            return hil_health.hub_worker_d_state()[0]

    def test_detects_only_uninterruptible_hub_workers(self):
        got = self.scan({
            11: ('kworker/14:6+usb_hub_wq', 'D', b''),   # the wedge
            12: ('kworker/2:1+usb_hub_wq', 'S', b''),    # busy but progressing
            13: ('kworker/3:0+events', 'D', b''),        # a different workqueue
            14: ('testusb', 'D', b'testusb\x00'),        # not a kworker
        })
        self.assertEqual(got, {11})

    def test_unreadable_and_racing_entries_are_skipped(self):
        got = self.scan({21: (None, 'D', b''), 22: ('kworker/1:1+usb_hub_wq', 'D', b'')})
        self.assertEqual(got, {22})

    def test_healthy_rig_is_empty(self):
        self.assertEqual(self.scan({31: ('kworker/1:1+usb_hub_wq', 'S', b'')}), set())

    def test_incomplete_when_no_kworker_is_visible(self):
        """A restricted /proc hides root-owned kernel threads while our own entry still
        reads fine, so counting any readable process would pass on ourselves alone."""
        with TemporaryDirectory() as td:
            root = Path(td)
            make_proc(root, {70: ('python3', 'S', b'python3 hil_test.py\x00')})
            hil_health.PROC = root
            _, complete = hil_health.hub_worker_d_state()
        self.assertFalse(complete)

    def test_complete_when_kworkers_are_visible(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            make_proc(root, {71: ('kworker/0:1-events', 'S', b'')})
            hil_health.PROC = root
            _, complete = hil_health.hub_worker_d_state()
        self.assertTrue(complete)

    def test_unreadable_proc_does_not_raise(self):
        hil_health.PROC = Path('/nonexistent-proc-for-test')
        self.assertEqual(hil_health.hub_worker_d_state()[0], set())


class UsbfsDState(ProcCase):
    def scan(self, procs, with_pid1=True):
        with TemporaryDirectory() as td:
            root = Path(td)
            make_proc(root, procs, with_pid1=with_pid1)
            hil_health.PROC = root
            return hil_health.usbfs_d_state()

    def test_detects_usbfs_path_holder(self):
        stuck, complete = self.scan({
            41: (None, 'D', b'/home/h/testusb\x00-D\x00/dev/bus/usb/013/029\x00-t\x0010\x00'),
            42: (None, 'S', b'openocd\x00-c\x00/dev/bus/usb/013/030\x00'),  # not stuck
            43: (None, 'D', b'python3\x00unrelated.py\x00'),                # unrelated
        })
        self.assertEqual([pid for pid, _ in stuck], [41])
        self.assertIn('/dev/bus/usb/013/029', stuck[0][1])
        self.assertNotIn('\x00', stuck[0][1])  # NULs rendered as spaces
        self.assertTrue(complete)

    def test_detects_libusb_tools_that_carry_no_usbfs_path(self):
        """openocd and JLinkExe reach usbfs through libusb and are invoked with a probe
        serial, so matching '/dev/bus/usb' alone cannot see the processes an incident
        actually strands -- the three D-state openocds of 2026-07-30 would have scored 0."""
        stuck, _ = self.scan({
            51: (None, 'D', b'openocd\x00-c\x00adapter serial BC49\x00'),
            52: (None, 'D', b'JLinkExe\x00-USB\x00000831915224\x00'),
            53: (None, 'D', b'python3\x00unrelated.py\x00'),
        })
        self.assertEqual(sorted(pid for pid, _ in stuck), [51, 52])

    def test_kworker_without_cmdline_is_ignored(self):
        stuck, _ = self.scan({54: ('kworker/1:1+usb_hub_wq', 'D', b'')})
        self.assertEqual(stuck, [])

    def test_restricted_proc_is_reported_as_incomplete(self):
        """hidepid=2 / ProtectProc=invisible hide exactly the root-owned entries that
        matter, so a clean scan there means 'unknown', never 'healthy'."""
        _, complete = self.scan({61: (None, 'D', b'testusb\x00')}, with_pid1=False)
        self.assertFalse(complete)


class HubWorkerWedged(unittest.TestCase):
    """A wedged worker must be caught despite dipping to R, and a busy one must not be
    mistaken for it."""

    def setUp(self):
        self.slept = []
        self.orig = hil_health.hub_worker_d_state

    def tearDown(self):
        hil_health.hub_worker_d_state = self.orig

    def stub(self, samples):
        padded = list(samples) + [set()] * hil_health.CONFIRM_SAMPLES
        it = iter(padded)
        hil_health.hub_worker_d_state = lambda: (set(next(it)), True)
        return hil_health.hub_worker_wedged(sleep=self.slept.append)[0]

    def test_healthy_stops_early_and_barely_sleeps(self):
        self.assertEqual(self.stub([set()]), set())
        self.assertLessEqual(len(self.slept), 1)

    def test_transient_worker_is_not_a_wedge(self):
        self.assertEqual(self.stub([{7}]), set())

    def test_a_different_pid_stuck_later_is_not_a_wedge(self):
        self.assertEqual(self.stub([{7}, {8}]), set())

    def test_same_pid_across_every_sample_is_a_wedge(self):
        self.assertEqual(self.stub([{7}] * hil_health.CONFIRM_SAMPLES), {7})

    def test_momentary_runnable_sample_does_not_clear_a_real_wedge(self):
        samples = [{7}] * hil_health.CONFIRM_SAMPLES
        samples[2] = set()
        self.assertEqual(self.stub(samples), {7})

    def test_runnable_on_the_FIRST_sample_does_not_clear_a_real_wedge(self):
        """Regression: an early-out on the first empty sample made sample 0 a
        zero-tolerance gate and undid CONFIRM_MIN_HITS entirely. The stuck worker reads R
        about 1.3% of the time, so that lost a genuinely wedged rig on ~1 run in 75."""
        samples = [{7}] * hil_health.CONFIRM_SAMPLES
        samples[0] = set()
        self.assertEqual(self.stub(samples), {7})

    def test_mostly_absent_worker_stays_below_the_threshold(self):
        samples = [set()] * hil_health.CONFIRM_SAMPLES
        samples[0] = {7}
        samples[3] = {7}
        self.assertEqual(self.stub(samples), set())


class HubWorkerWedgedCompleteness(unittest.TestCase):
    """The completeness flag is ANDed across samples, and the early break must not let a
    later unreadable sample go unnoticed by ending the loop first."""

    def setUp(self):
        self.orig = hil_health.hub_worker_d_state

    def tearDown(self):
        hil_health.hub_worker_d_state = self.orig

    def stub(self, samples):
        it = iter(list(samples) + [(set(), True)] * hil_health.CONFIRM_SAMPLES)
        hil_health.hub_worker_d_state = lambda: next(it)
        return hil_health.hub_worker_wedged(sleep=lambda _s: None)

    def test_all_readable_reports_complete(self):
        _, ok = self.stub([(set(), True)] * hil_health.CONFIRM_SAMPLES)
        self.assertTrue(ok)

    def test_one_unreadable_sample_makes_the_whole_scan_incomplete(self):
        samples = [({7}, True)] * hil_health.CONFIRM_SAMPLES
        samples[2] = ({7}, False)
        pids, ok = self.stub(samples)
        self.assertEqual(pids, {7})
        self.assertFalse(ok)

    def test_incompleteness_on_the_first_sample_survives_an_early_break(self):
        """A clean-but-unreadable first sample ends the loop; the flag must still say so."""
        _, ok = self.stub([(set(), False)])
        self.assertFalse(ok)


class Check(unittest.TestCase):
    def setUp(self):
        self.orig = (hil_health.hub_worker_d_state, hil_health.usbfs_d_state)

    def tearDown(self):
        hil_health.hub_worker_d_state, hil_health.usbfs_d_state = self.orig

    def stub(self, hub_samples, stale=(), hub_complete=True, usbfs_complete=True):
        padded = list(hub_samples) + [set()] * hil_health.CONFIRM_SAMPLES
        it = iter(padded)
        hil_health.hub_worker_d_state = lambda: (set(next(it)), hub_complete)
        hil_health.usbfs_d_state = lambda: (list(stale), usbfs_complete)
        return hil_health.check(sleep=lambda _s: None)

    def test_healthy_is_clean(self):
        self.assertEqual(self.stub([set()]), ('', '', ''))

    def test_wedged_hub_worker_is_fatal(self):
        cause, detail, _ = self.stub([{7}] * hil_health.CONFIRM_SAMPLES)
        self.assertEqual(cause, 'wedged')
        self.assertIn('[7]', detail)
        self.assertIn('usb_hub_wq', detail)

    def test_usbfs_holder_alone_is_a_warning_not_fatal(self):
        """A healthy in-flight testusb is uninterruptible for most of every usbtest case,
        and the rig supports a dev run alongside CI -- aborting on that alone would fail
        healthy runs and prescribe a host power cycle for nothing."""
        cause, _, warn = self.stub([set()], stale=[(99, 'testusb -D /dev/bus/usb/013/029')])
        self.assertEqual(cause, '')
        self.assertIn('99', warn)

    def test_restricted_proc_fails_closed(self):
        """kworkers are root-owned and testusb runs under sudo, so a restricted /proc hides
        exactly what the scan looks for -- an unknown result must not read as healthy."""
        cause, detail, _ = self.stub([set()], hub_complete=False)
        self.assertEqual(cause, 'unreadable')
        self.assertIn('restricted', detail)

    def test_a_confirmed_wedge_outranks_an_incomplete_scan(self):
        """Discarding a confirmed wedge because some unrelated /proc entry was unreadable
        would tell the operator not to power-cycle a rig that genuinely cannot run."""
        cause, detail, _ = self.stub([{7}] * hil_health.CONFIRM_SAMPLES, hub_complete=False)
        self.assertEqual(cause, 'wedged')
        self.assertIn('[7]', detail)


class CheckCompletenessWiring(unittest.TestCase):
    """The fail-closed verdict must key on the HUB probe's own readability. Wiring it to
    usbfs's flag was wrong both ways: an unreadable cmdline of some unrelated process would
    abort a run whose hub scan was fine, and unreadable kworker entries would pass as
    healthy while every cmdline read cleanly."""

    def setUp(self):
        self.orig = (hil_health.hub_worker_d_state, hil_health.usbfs_d_state)

    def tearDown(self):
        hil_health.hub_worker_d_state, hil_health.usbfs_d_state = self.orig

    def test_unreadable_usbfs_alone_does_not_abort(self):
        hil_health.hub_worker_d_state = lambda: (set(), True)
        hil_health.usbfs_d_state = lambda: ([(99, 'openocd -c adapter serial X')], False)
        cause, _, warn = hil_health.check(sleep=lambda _s: None)
        self.assertEqual(cause, '')
        self.assertIn('99', warn)          # the evidence must survive
        self.assertIn('incomplete', warn)  # and the caveat must be stated

    def test_unreadable_hub_scan_aborts(self):
        hil_health.hub_worker_d_state = lambda: (set(), False)
        hil_health.usbfs_d_state = lambda: ([], True)
        cause, _, _ = hil_health.check(sleep=lambda _s: None)
        self.assertEqual(cause, 'unreadable')

    def test_unreadable_return_keeps_the_dstate_evidence(self):
        hil_health.hub_worker_d_state = lambda: (set(), False)
        hil_health.usbfs_d_state = lambda: ([(207921, 'openocd -c adapter serial Y')], True)
        _, _, warn = hil_health.check(sleep=lambda _s: None)
        self.assertIn('207921', warn)


class ShutdownPool(unittest.TestCase):
    def test_returns_true_when_the_pool_terminates(self):
        pool = Pool(processes=1)
        try:
            self.assertTrue(hil_health.shutdown_pool(pool, grace=30))
        finally:
            pool.terminate()

    def test_returns_false_instead_of_blocking_forever(self):
        """The real failure is a worker in uninterruptible sleep, which cannot be created
        from userspace. What matters is that shutdown_pool gives up on the deadline rather
        than hanging, because the caller must then abandon the pool to free the job slot."""
        # Cancellable, not time.sleep(3600): shutdown_pool returns while its daemon thread
        # is still inside terminate(), and an uninterruptible sleep there outlives the test.
        # The next test alphabetically forks a real Pool, so the leaked thread made it
        # fork-from-multithreaded ('DeprecationWarning: ... may lead to deadlocks in the
        # child') and its result order-dependent. addCleanup releases it either way.
        release = threading.Event()
        self.addCleanup(release.set)

        class NeverDies:
            def terminate(self):
                release.wait(3600)

        start = time.monotonic()
        self.assertFalse(hil_health.shutdown_pool(NeverDies(), grace=0.5))
        self.assertLess(time.monotonic() - start, 10)

    def test_a_raising_terminate_counts_as_failure(self):
        """The thread dies on the exception, so is_alive() goes False -- which would report
        success for a pool that is just as alive as if terminate() had hung."""
        class Explodes:
            def terminate(self):
                raise RuntimeError('boom')

        self.assertFalse(hil_health.shutdown_pool(Explodes(), grace=5))


class ChildProcs(ProcCase):
    """A pool worker's own group is OUR group (multiprocessing never setpgid's), so its
    children can only be found by walking ppid -> pgrp in /proc."""

    def scan(self, pids, procs):
        """`procs` maps pid -> (comm, ppid, pgrp); a None comm omits the stat file."""
        with TemporaryDirectory() as td:
            root = Path(td)
            for p, (comm, ppid, pgrp) in procs.items():
                d = root / str(p)
                d.mkdir()
                if comm is not None:
                    (d / 'stat').write_text(f'{p} ({comm}) S {ppid} {pgrp} 0 0 -1 0 0\n')
            (root / 'not-a-pid').mkdir()
            hil_health.PROC = root
            return hil_health.child_procs(pids)

    def test_finds_direct_children_only(self):
        got = self.scan([100], {
            100: ('python3', 1, 4242),        # the worker itself
            201: ('openocd', 100, 201),       # its detached flasher
            202: ('usbtest.py', 100, 202),    # a second detached session
            303: ('unrelated', 7, 303),       # someone else's child
        })
        self.assertEqual({100: [(201, 201), (202, 202)]},
                         {k: sorted(v) for k, v in got.items()})

    def test_covers_every_parent_in_one_walk(self):
        """One pass for all workers, not one pass each: this runs on the free-the-runner
        path, and per-parent walks would also see different snapshots."""
        got = self.scan([100, 101], {
            201: ('openocd', 100, 201),
            202: ('JLinkExe', 101, 202),
        })
        self.assertEqual(got, {100: [(201, 201)], 101: [(202, 202)]})

    def test_parses_a_comm_containing_spaces_and_parens(self):
        """A naive split() on the whole line would read the wrong fields."""
        got = self.scan([100], {500: ('we ) ird', 100, 500)})
        self.assertEqual(got, {100: [(500, 500)]})

    def test_reports_a_child_that_shares_our_group(self):
        """subprocess.run children (arecord, iperf) get no new session, so they land in
        our group. They must still be REPORTED -- kill_pool_children signals them by pid,
        since killpg on that group would take down the run itself."""
        got = self.scan([100], {201: ('arecord', 100, 4242)})
        self.assertEqual(got, {100: [(201, 4242)]})

    def test_tolerates_unreadable_and_truncated_entries(self):
        got = self.scan([100], {
            201: (None, 0, 0),                # stat missing (exited mid-scan)
            202: ('openocd', 100, 202),       # still found
        })
        self.assertEqual(got, {100: [(202, 202)]})

    def test_returns_empty_when_proc_is_unreadable(self):
        hil_health.PROC = Path('/nonexistent-proc-for-test')
        self.assertEqual(hil_health.child_procs([100]), {})


class FakeProc:
    """Stands in for a multiprocessing worker: kill_pool_children goes through
    is_alive() and Process.kill(), whose internal returncode guard is what protects
    against signalling a recycled pid."""

    def __init__(self, pid, alive=True):
        self.pid = pid
        self._alive = alive
        self.killed = False

    def is_alive(self):
        return self._alive

    def kill(self):
        self.killed = True


class KillWorkerChildren(unittest.TestCase):
    # os.getpgid/killpg are stubbed for the whole class: FakeProc pids are literals like
    # 101, which are live pids on a real machine, so an unstubbed killpg SIGKILLs a real
    # process GROUP. That happened while writing this and killed the test run itself.
    """What the workers spawned, killed while their parents are still alive.

    Verified premise: Pool.terminate() reaps a worker that is merely waiting in
    communicate() on a wedged flasher, reparenting that flasher to init -- so this must
    run BEFORE shutdown_pool(), or the ppid link is gone and a successful terminate()
    skips the cleanup entirely."""

    OWN_PGID = 4242

    def setUp(self):
        self.orig_children = hil_health.child_procs
        self.orig_members = hil_health._pgid_members
        self.orig_killpg, self.orig_kill = os.killpg, os.kill
        self.orig_getpgid = os.getpgid
        # _sweep_survivors walks the REAL /proc for each signalled group. Group 900 is an
        # ordinary pgid, so on a host that has one those pids reach _kill_and_confirm and
        # the assertions below depend on the reviewer's boot ordering -- in a suite that is
        # now a blocking pre-commit hook for every src/ commit.
        hil_health._pgid_members = lambda pgid: []
        self.groups, self.pids = [], []
        self.children = {}                              # worker pid -> [(pid, pgid), ...]
        hil_health.child_procs = lambda pids: self.children
        os.killpg = lambda pgid, sig: self.groups.append((pgid, sig))
        os.kill = lambda pid, sig: self.pids.append((pid, sig))
        os.getpgid = lambda pid: self.OWN_PGID

    def tearDown(self):
        hil_health.child_procs = self.orig_children
        hil_health._pgid_members = self.orig_members
        os.killpg, os.kill = self.orig_killpg, self.orig_kill
        os.getpgid = self.orig_getpgid

    def test_kills_a_detached_child_by_group(self):
        """Flashers are spawned with start_new_session=True, so one killpg also reaps
        whatever they spawned; a plain kill would leave them holding the probe with no
        timeout enforcer left alive."""
        w = FakeProc(101)
        self.children = {101: [(900, 900)]}

        class FakePool:
            _pool = [w]
        self.assertEqual(hil_health.kill_worker_children(FakePool()), 1)
        self.assertEqual(self.groups, [(900, signal.SIGKILL)])
        self.assertEqual(self.pids, [])
        self.assertFalse(w.killed)                      # the WORKER is not this one's job

    def test_kills_a_same_group_child_by_pid(self):
        """arecord/iperf/gio go through plain subprocess.run and stay in OUR group, where
        killpg would take down the run itself -- but they must still die, or a blocked
        arecord keeps holding the wedged device."""
        w = FakeProc(101)
        self.children = {101: [(900, self.OWN_PGID)]}

        class FakePool:
            _pool = [w]
        hil_health.kill_worker_children(FakePool())
        self.assertEqual(self.groups, [])               # never our own group
        # SIGKILL, then a (pid, 0) probe: signalling is not dying, so the kill is always
        # confirmed -- see _kill_and_confirm.
        self.assertIn((900, signal.SIGKILL), self.pids)
        self.assertIn((900, 0), self.pids)

    def test_signals_pids_only_when_our_group_is_unknown(self):
        """If getpgid(0) fails we cannot tell our group from a detached one, so killpg is
        never safe -- fall back to per-pid signals rather than guessing."""
        def boom(pid):
            raise OSError('no pgid')
        os.getpgid = boom
        w = FakeProc(101)
        self.children = {101: [(900, 900)]}

        class FakePool:
            _pool = [w]
        hil_health.kill_worker_children(FakePool())
        self.assertEqual(self.groups, [])
        self.assertIn((900, signal.SIGKILL), self.pids)

    def test_covers_a_dead_workers_orphans(self):
        """A worker reaped between the snapshot and now leaves its flasher running. The
        children are keyed off the snapshot, not off is_alive(), so they still die."""
        w = FakeProc(101, alive=False)
        self.children = {101: [(900, 900)]}

        class FakePool:
            _pool = [w]
        self.assertEqual(hil_health.kill_worker_children(FakePool()), 1)
        self.assertEqual(self.groups, [(900, signal.SIGKILL)])

    def test_no_signal_when_the_workers_spawned_nothing(self):
        w = FakeProc(101)                               # no self.children entry

        class FakePool:
            _pool = [w]
        self.assertEqual(hil_health.kill_worker_children(FakePool()), 0)
        self.assertEqual((self.groups, self.pids), ([], []))

    def test_includes_the_managers_children(self):
        mgr_proc = FakeProc(402)
        self.children = {402: [(900, 900)]}

        class FakePool:
            _pool = []

        class FakeManager:
            _process = mgr_proc
        self.assertEqual(hil_health.kill_worker_children(FakePool(), FakeManager()), 1)


class SweepSurvivors(unittest.TestCase):
    """killpg cannot report a partial kill: kill(2) returns success when the signal
    reached at least one group member, so a group holding any user-owned process masks
    EPERM on a root-owned one. Measured on this rig -- killpg on {user sh, root sleep}
    raised nothing and left the root process running. testusb runs under sudo, so that
    root-owned member is precisely the usbfs holder."""

    def setUp(self):
        self.orig_members = hil_health._pgid_members
        self.orig_kill, self.orig_run = os.kill, hil_health.subprocess.run
        self.sudo_calls = []
        hil_health.subprocess.run = lambda *a, **k: self.sudo_calls.append(a[0])

    def tearDown(self):
        hil_health._pgid_members = self.orig_members
        os.kill, hil_health.subprocess.run = self.orig_kill, self.orig_run

    def test_escalates_to_sudo_for_a_root_owned_survivor(self):
        hil_health._pgid_members = lambda pgid: [900]
        state = {'alive': True}

        def fake_kill(pid, sig):
            if sig == 0:
                if state['alive']:
                    return
                raise ProcessLookupError()
            raise PermissionError()      # root-owned: our SIGKILL is refused
        os.kill = fake_kill
        state['alive'] = False           # sudo kill worked
        self.assertEqual(hil_health._sweep_survivors({77}), [])
        self.assertEqual(self.sudo_calls, [['sudo', '-n', 'kill', '-9', '900']])

    def test_reports_a_survivor_that_outlasts_sudo(self):
        """Still alive after sudo means D state -- unkillable by anyone. The caller must
        say so rather than report a clean sweep."""
        hil_health._pgid_members = lambda pgid: [900]
        self.orig_state = hil_health._state
        self.addCleanup(lambda: setattr(hil_health, '_state', self.orig_state))
        hil_health._state = lambda d: 'D'   # genuinely stuck, not a zombie

        def fake_kill(pid, sig):
            if sig == 0:
                return                   # still there
            raise PermissionError()
        os.kill = fake_kill
        self.assertEqual(hil_health._sweep_survivors({77}), [900])

    def test_eperm_on_the_liveness_probe_means_alive(self):
        """kill(pid, 0) -> EPERM says the process EXISTS and is not ours to signal: the
        root-owned testusb this sweep is chasing. Verified against a real `sudo sleep`.
        Folding it into a broad OSError handler reported it as successfully swept."""
        hil_health._pgid_members = lambda pgid: [900]
        os.kill = self._raise(PermissionError)
        self.assertEqual(hil_health._sweep_survivors({77}), [900])

    def test_esrch_on_the_liveness_probe_means_gone(self):
        hil_health._pgid_members = lambda pgid: [900]
        os.kill = self._raise(ProcessLookupError)
        self.assertEqual(hil_health._sweep_survivors({77}), [])

    @staticmethod
    def _raise(exc):
        def fake(pid, sig):
            raise exc()
        return fake

    def test_a_root_owned_zombie_is_not_a_survivor(self):
        """EPERM alone does not mean alive: an already-reaped root-owned process answers
        kill(pid, 0) with EPERM exactly like a live one, so the state check must come
        FIRST or every successful `sudo kill` is reported as a survivor still holding the
        device."""
        hil_health._pgid_members = lambda pgid: [900]
        self.orig_state = hil_health._state
        self.addCleanup(lambda: setattr(hil_health, '_state', self.orig_state))
        hil_health._state = lambda d: 'Z'
        os.kill = self._raise(PermissionError)
        self.assertEqual(hil_health._sweep_survivors({77}), [])

    def test_a_zombie_is_not_a_survivor(self):
        """A killed-but-unreaped child still answers kill(pid, 0). Reporting it as
        holding the device would raise a false alarm on every clean sweep."""
        hil_health._pgid_members = lambda pgid: [900]
        self.orig_state = hil_health._state
        self.addCleanup(lambda: setattr(hil_health, '_state', self.orig_state))
        hil_health._state = lambda d: 'Z'
        os.kill = lambda pid, sig: None    # signal 'succeeds', pid still listed
        self.assertEqual(hil_health._sweep_survivors({77}), [])

    def test_ignores_members_that_already_exited(self):
        hil_health._pgid_members = lambda pgid: [900]

        def fake_kill(pid, sig):
            raise ProcessLookupError()
        os.kill = fake_kill
        self.assertEqual(hil_health._sweep_survivors({77}), [])
        self.assertEqual(self.sudo_calls, [])


class KillPoolChildren(unittest.TestCase):
    """The worker processes themselves.

    Verified premise: an orphaned pool worker keeps the CI runner's stdout pipe open, so a
    reader never sees EOF even after the parent exits.

    Fakes throughout: FakeProc.kill() only sets a flag, so nothing here can signal a real
    process. That matters historically -- an earlier revision drove this through
    os.pidfd_open with literal pids (101, 102), which exist on a real machine, so the suite
    was asking the kernel to signal unrelated system processes and was saved only by EPERM.
    Keep the fake in charge of kill(); never let a test reach os.kill/os.killpg with a
    live pid."""

    def test_signals_every_live_worker(self):
        a, b = FakeProc(101), FakeProc(102)

        class FakePool:
            _pool = [a, b]
        self.assertEqual(hil_health.kill_pool_children(FakePool()), 2)
        self.assertTrue(a.killed and b.killed)

    def test_skips_a_reaped_worker(self):
        """Process.kill() re-checks returncode internally, but skipping a dead child keeps
        the signalled count honest for the operator-facing banner."""
        live, dead = FakeProc(201), FakeProc(202, alive=False)

        class FakePool:
            _pool = [live, dead]
        self.assertEqual(hil_health.kill_pool_children(FakePool()), 1)
        self.assertTrue(live.killed)
        self.assertFalse(dead.killed)

    def test_also_kills_the_manager(self):
        """Manager() is a separate child holding the same descriptors, and os._exit skips
        its finalizer, so leaving it behind defeats the whole purpose."""
        worker, mgr_proc = FakeProc(401), FakeProc(402)

        class FakePool:
            _pool = [worker]

        class FakeManager:
            _process = mgr_proc
        self.assertEqual(hil_health.kill_pool_children(FakePool(), FakeManager()), 2)
        self.assertTrue(mgr_proc.killed)

    def test_tolerates_a_pool_without_workers(self):
        class NoPool:
            _pool = None
        self.assertEqual(hil_health.kill_pool_children(NoPool()), 0)


class WriteTimeoutReport(unittest.TestCase):
    def test_prefix_carries_the_preflight_diagnosis(self):
        """The timeout aborts before accumulate_report, so without the prefix the artifact
        and the PR comment lose the one line saying WHY the pool never finished."""
        with TemporaryDirectory() as td:
            d = Path(td)
            hil_health.write_timeout_report(d, [{'name': 'b1'}], 4200, 'r.md',
                                            prefix='> **wedged usb_hub_wq worker.**\n')
            out = (d / 'r.md').read_text()
        self.assertTrue(out.startswith('> **wedged usb_hub_wq worker.**'))
        self.assertIn('timed out after 4200s', out)
        self.assertIn('- b1', out)

    def test_writes_a_report_where_there_would_be_none(self):
        with TemporaryDirectory() as td:
            hil_health.write_timeout_report(Path(td), [{'name': 'ra6m5_ek'}], 4200,
                                            'hil_report.md')
            md = (Path(td) / 'hil_report.md').read_text()
        self.assertIn('4200s', md)
        self.assertIn('ra6m5_ek', md)

    def test_keeps_a_previous_attempts_table(self):
        with TemporaryDirectory() as td:
            path = Path(td) / 'hil_report.md'
            path.write_text('| board | cdc_msc |\n')
            hil_health.write_timeout_report(Path(td), [{'name': 'b1'}], 4200, 'hil_report.md')
            md = path.read_text()
        self.assertIn('abandoned', md)
        self.assertIn('| board | cdc_msc |', md)
        self.assertLess(md.index('abandoned'), md.index('| board |'))

    def test_custom_banner_is_used(self):
        with TemporaryDirectory() as td:
            hil_health.write_timeout_report(Path(td), [], 0, 'hil_report.md',
                                            banner='**refused to start.**\n')
            self.assertIn('refused to start', (Path(td) / 'hil_report.md').read_text())

    def test_unwritable_dir_does_not_raise(self):
        """The caller may be about to os._exit; losing the report must not also lose the
        exit path."""
        hil_health.write_timeout_report(Path('/proc/nonexistent/nope'), [], 0, 'x.md')


if __name__ == '__main__':
    unittest.main(verbosity=1)
