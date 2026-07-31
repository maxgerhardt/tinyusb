#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rig health probes: is the host USB stack already wedged before a HIL run starts?

A usb_hub_wq worker that never leaves hub_port_reset holds its hub's device lock forever.
Every later open() of a device whose lock it holds blocks uninterruptibly, so testusb and
the flashers pile up in D state and cannot be killed -- SIGKILL is not delivered to a task
in uninterruptible sleep. On a runner with a single job slot that strands the job and
everything queued behind it.

check() only REPORTS that state; it never aborts, and hil_test.check_rig_health() runs the
whole fleet anyway. The rig is unattended and every remedy is manual, so refusing to start
would strand the fleet as well as the runner. Containment is the pool guard and the job
ceiling, not refusal.

Also home to the pool/report helpers the run needs when it has to abandon a wedged pool.
Everything here is stdlib-only and reads /proc unprivileged: dmesg is restricted on the
rig, and the HIL test modules pull pyserial/pymtp, so keeping this importable on a bare
runner is what lets it be tested there.

Scope limitation: /proc gives no bus or controller affinity, so both probes are
host-global. Unrelated USB churn elsewhere on the machine can raise the hub-worker
signal; it is reported, never silently trusted.
"""
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

PROC = Path('/proc')
HUB_WQ = 'usb_hub_wq'
USBFS = '/dev/bus/usb/'
# Processes that reach usbfs through libusb never carry a /dev/bus/usb path in argv --
# they are invoked with a probe serial (openocd -c "adapter serial ...", JLinkExe -USB
# ...) -- so matching the path alone cannot see the very processes an incident strands.
USB_TOOLS = ('testusb', 'openocd', 'JLinkExe', 'JLinkGDBServer', 'JLinkRTTClient',
             'uhubctl', 'st-flash', 'st-info', 'lm4flash', 'esptool', 'wlink',
             # what flash_stlink/reset_stlink actually exec, and TI's dslite
             'STM32_Programmer_CLI', 'dslite',
             # a pool worker abandoned by kill_pool_children: pymtp/libusb are in-process,
             # so its cmdline is just the script -- the very leak this branch can create
             'hil_test.py')

# A legitimate hub_port_reset can sit in msleep for seconds, so one sample proves nothing
# -- but a wedged worker stays stuck.
#
# CONFIRM_MIN_HITS is deliberately below CONFIRM_SAMPLES: measured against a real wedge on
# ci.lan the stuck worker read D in 296 of 300 samples and R in the other 4, so demanding D
# in *every* sample missed a genuinely wedged rig roughly 6% of the time -- the one
# situation this must never miss. The window is (CONFIRM_SAMPLES-1)*CONFIRM_INTERVAL = 24s:
# the samples themselves are instantaneous, only the gaps between them cost time.
CONFIRM_SAMPLES = 5
CONFIRM_INTERVAL = 6.0
CONFIRM_MIN_HITS = CONFIRM_SAMPLES - 1

# How long to let a SIGKILL land before calling a process a survivor. Generous enough to
# cover scheduling delay on a loaded rig, short enough that a fleet-wide sweep stays quick.
CONFIRM_KILL_GRACE = 2.0


def _state(pid_dir: Path) -> str:
    """The state letter from /proc/<pid>/stat. comm can contain ')', so the field is
    located from the right rather than by splitting."""
    # bytes, not read_text(): read_text decodes with the LOCALE encoding, so under LANG=C
    # -- the default for systemd services and self-hosted runners -- a non-ASCII comm
    # raises UnicodeDecodeError and the entry silently vanishes from the scan. child_procs
    # already reads this file as bytes; keep the two identical.
    stat = (pid_dir / 'stat').read_bytes()
    return chr(stat[stat.rindex(b')') + 2])


def _pids():
    """/proc pid entries. Yields nothing rather than raising if /proc is unreadable."""
    try:
        entries = list(PROC.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name.isdigit():
            yield entry


def _scan_restricted() -> bool:
    """True when /proc enumeration is restricted (hidepid=2, ProtectProc=invisible), so an
    empty scan cannot be read as an all-clear: kworkers are root-owned and testusb runs
    under sudo, exactly the entries such a mount hides."""
    try:
        return not (PROC / '1' / 'stat').exists()
    except OSError:
        return True


def hub_worker_d_state() -> tuple[set[int], bool]:
    """(pids, complete) for usb_hub_wq kernel workers in uninterruptible sleep.

    kworkers have an empty cmdline, so this matches on comm, which carries the workqueue
    name while a worker is executing a work item -- for example 'kworker/14:6+usb_hub_wq'.
    An idle worker keeps the name with a '-' separator, which is why a single sample is
    never enough on its own; see hub_worker_wedged."""
    stuck, kworkers_seen = set(), 0
    for entry in _pids():
        try:
            # read_bytes, for the same reason _state does: read_text decodes with the
            # LOCALE encoding, so under LANG=C a non-ASCII comm raises UnicodeDecodeError,
            # which the handler below drops -- taking the entry out of BOTH the hub-worker
            # match and the kworkers_seen tally that gates the fail-closed verdict.
            comm = (entry / 'comm').read_bytes().decode('utf-8', 'replace')
        except (OSError, ValueError):
            continue           # raced with exit, or not readable by us
        if comm.startswith('kworker/'):
            kworkers_seen += 1
        if HUB_WQ not in comm:
            continue
        try:
            if _state(entry) == 'D':
                stuck.add(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue
    # Completeness is aggregate, not per-entry: one unreadable comm on an unrelated service
    # must not abort a healthy fleet -- that is the over-broad wiring that was wrong for
    # usbfs. It asks specifically whether ROOT-OWNED KERNEL threads were visible, because
    # those are what this probe needs and what a restricted /proc hides; counting any
    # readable process would pass on our own entry alone. A Linux host always has kworkers,
    # so seeing none means the scan could not observe the thing it exists to observe.
    # (hidepid=1/2 and ProtectProc are additionally caught by _scan_restricted: they deny
    # traversal into /proc/1, so the stat raises and it reports restricted. Verified.)
    return stuck, (not _scan_restricted() and kworkers_seen > 0)


def usbfs_d_state() -> tuple[list[tuple[int, str]], bool]:
    """((pid, cmdline)..., complete) for processes in uninterruptible sleep on USB.

    Matches either a usbfs path in argv or a known USB tool name, because libusb callers
    carry neither. `complete` is False when /proc enumeration is restricted or an entry
    could not be read -- a hidden entry might be the holder, so the caller must treat that
    as 'unknown', never as an all-clear."""
    stuck, complete = [], not _scan_restricted()
    for entry in _pids():
        try:
            raw = (entry / 'cmdline').read_bytes()
        except PermissionError:
            complete = False
            continue
        except OSError:
            continue
        cmd = raw.replace(b'\0', b' ').decode(errors='replace').strip()
        if not cmd:
            continue
        if USBFS not in cmd and not any(t in cmd for t in USB_TOOLS):
            continue
        try:
            if _state(entry) == 'D':
                stuck.append((int(entry.name), cmd))
        except PermissionError:
            # The docstring promises `complete` is False when an entry could not be read,
            # and usbtest.wedged_pids does exactly this -- a cmdline that is world-readable
            # while stat is not would otherwise be reported as "scan complete, nothing
            # stuck" here and "cannot rule it out" there, for the same process.
            complete = False
        except (OSError, ValueError, IndexError):
            continue
    # Per-entry sensitivity is fine here: this flag only annotates a warning, never aborts.
    return stuck, complete


def hub_worker_wedged(sleep=time.sleep) -> tuple[set[int], bool]:
    """PIDs of usb_hub_wq workers that are stuck rather than merely busy, confirmed across
    a sampling window.

    A single sample is wrong in both directions: it misses a real wedge (the worker is
    briefly runnable between msleep() calls) and it flags a healthy one (the hub is often
    legitimately mid-reset). `sleep` is injectable so tests need not pay the window."""
    hits: dict[int, int] = {}
    complete = True
    for i in range(CONFIRM_SAMPLES):
        if i:
            sleep(CONFIRM_INTERVAL)
        pids, ok = hub_worker_d_state()
        complete = complete and ok
        for pid in pids:
            hits[pid] = hits.get(pid, 0) + 1
        # Stop only once the threshold has become unreachable. This cannot fire at i=0
        # (0 + 4 >= 4), so a healthy rig always pays exactly one CONFIRM_INTERVAL -- ~6s,
        # measured. That is deliberate: breaking on the first empty sample would make
        # sample 0 a zero-tolerance gate and undo CONFIRM_MIN_HITS, which exists precisely
        # because the stuck worker dips to R.
        if max(hits.values(), default=0) + (CONFIRM_SAMPLES - 1 - i) < CONFIRM_MIN_HITS:
            break
    return {pid for pid, n in hits.items() if n >= CONFIRM_MIN_HITS}, complete


def check(sleep=time.sleep) -> tuple[str, str, str]:
    """(cause, detail, warning). cause is '' when usable, 'unreadable' when the scan could
    not be trusted, or 'wedged' when a hub worker is genuinely stuck -- the caller must not
    print a hardware diagnosis for an unreadable probe.

    A D-state process on usbfs is NOT fatal on its own: a healthy in-flight testusb is
    uninterruptible for most of every usbtest case, and the rig deliberately supports a dev
    run alongside CI, so aborting on that alone would fail healthy runs. It is reported as
    a warning and only becomes damning alongside a wedged worker."""
    hub, hub_complete = hub_worker_wedged(sleep)
    stale, usbfs_complete = usbfs_d_state()
    notes = [f'pid {pid} in D state on USB: {cmd}' for pid, cmd in stale]
    if not usbfs_complete:
        notes.append('the usbfs half of the scan was incomplete (restricted /proc), so the '
                     'D-state list may be short')

    # A confirmed wedge outranks an incomplete scan: the observation already stands on its
    # own, and reporting only 'probe problem' would tell the operator not to power-cycle a
    # rig that genuinely cannot run.
    if not hub_complete and not hub:
        # Fail closed. Every usb_hub_wq kworker is root-owned and testusb runs under sudo,
        # so a restricted /proc hides exactly the entries this scan exists to find: an
        # already-wedged rig would look identical to a healthy one and the fleet would be
        # flashed straight into the convoy. Same rule as usbtest.wedged_pids(), whose
        # caller must treat an unreadable entry as unrecovered rather than an all-clear.
        return 'unreadable', (
            '/proc enumeration is restricted (hidepid, ProtectProc, or an unreadable '
            'entry), so a wedged usb_hub_wq worker cannot be ruled out'), '; '.join(notes)
    fatal = ''
    if hub:
        window = int((CONFIRM_SAMPLES - 1) * CONFIRM_INTERVAL)
        fatal = (f'usb_hub_wq worker(s) {sorted(hub)} in uninterruptible sleep for at least '
                 f'{CONFIRM_MIN_HITS} of {CONFIRM_SAMPLES} samples over {window}s: a hub '
                 f'device lock is held and will not be released')

    return ('wedged' if fatal else ''), fatal, '; '.join(notes)


def shutdown_pool(pool, grace: float = 30) -> bool:
    """terminate() a worker Pool without ever blocking forever.

    multiprocessing joins its workers unbounded, and a worker in uninterruptible sleep
    (wedged usbfs) never reaps -- so terminate() itself hangs, taking the runner's only job
    slot with it. Returns False when the pool refuses to die within `grace`, at which point
    the caller must abandon it; a terminate() that *raises* also counts as failure, since
    the pool is just as alive as if it had hung."""
    outcome = {}

    def _term():
        try:
            pool.terminate()
            outcome['ok'] = True
        except BaseException as e:  # noqa: BLE001 - any failure means the pool is still up
            # Say what happened. Pool._terminate_pool really can raise (CPython:
            # AssertionError 'Cannot have cache with result_handler not alive'), and a
            # silently swallowed one is indistinguishable here from an unkillable D-state
            # worker -- so the caller would tell the operator to power-cycle the host over
            # what is actually a bug in this file.
            outcome['err'] = e
            print(f'warning: Pool.terminate() raised {type(e).__name__}: {e}', flush=True)

    t = threading.Thread(target=_term, daemon=True)
    t.start()
    t.join(grace)
    # Decide on the thread, not on the dict: _term may set outcome['ok'] after join(grace)
    # has already expired, which would report a merely-slow terminate as a success on one
    # read and as abandoned on another. Still inside terminate() == not shut down.
    if t.is_alive():
        return False
    return outcome.get('ok', False)


def child_procs(pids) -> dict:
    """{parent pid: [(child pid, child pgid), ...]} for `pids`, from ONE walk of /proc.

    One pass for every parent rather than one pass each: this runs on the path whose whole
    job is to free the CI runner's slot quickly, and a per-parent walk would additionally
    match each parent against a different snapshot.

    Both fields are returned because the two kinds of child need different signals, and
    only the caller can tell them apart safely -- see kill_pool_children."""
    wanted = set(pids)
    out: dict = {}
    for entry in _pids():
        try:
            stat = (entry / 'stat').read_bytes()
        except OSError:
            continue      # exited between the scan and the read, or not readable
        # Fields are positional but comm (field 2) is parenthesised and may itself contain
        # spaces and ')' -- so split only what follows the LAST ')': state, ppid, pgrp, ...
        try:
            fields = stat[stat.rindex(b')') + 2:].split()
            ppid, pgid = int(fields[1]), int(fields[2])
        except (ValueError, IndexError):
            continue      # truncated or unparsable stat line
        if ppid in wanted:
            out.setdefault(ppid, []).append((int(entry.name), pgid))
    return out


def _pool_procs(pool, extra) -> list:
    """The pool's worker Process objects, plus each extra's own process.

    Manager() runs in its own child process and inherits the same descriptors as the
    workers, so leaving it behind defeats the point: os._exit skips its finalizer."""
    procs = list(getattr(pool, '_pool', []) or [])
    for e in extra:
        procs.append(getattr(e, '_process', e))
    return procs


def kill_worker_children(pool, *extra) -> int:
    """SIGKILL what the pool's workers spawned. Returns how many were signalled.

    Call this BEFORE shutdown_pool(), not after. The common wedge is a flasher or testusb
    stuck in D state while its Python worker merely waits in communicate() -- and that
    worker is perfectly interruptible, so Pool.terminate() reaps it and its openocd is
    reparented to init. That erases the ppid link this walk matches on, and if terminate()
    then succeeds nothing would look for it at all: the stray keeps the probe and its
    usbfs node for whichever job runs next, with the run_cmd timeout that would have
    killed it gone along with its parent.

    Signalling the worker's own group instead would not work. A forked pool worker
    inherits OUR process group (multiprocessing never setpgid's), so that group is the one
    we must never touch; and hil_flash.run_cmd starts every flasher with
    start_new_session=True, in a group of its own that the worker's group never covers."""
    procs = _pool_procs(pool, extra)
    kids = child_procs(getattr(p, 'pid', None) for p in procs if p is not None)
    try:
        own = os.getpgid(0)
    except OSError:
        own = None        # cannot tell our own group apart: never killpg, signal pids only
    signalled = 0
    denied, groups, direct = [], set(), []
    for children in kids.values():
        for cpid, cpgid in children:
            try:
                if own is not None and cpgid != own:
                    # A run_cmd child: its own session, so one killpg also reaps anything
                    # it spawned (openocd's helpers, testusb under sudo). Recorded because
                    # killpg CANNOT report a partial kill -- see _sweep_survivors.
                    os.killpg(cpgid, signal.SIGKILL)
                    groups.add(cpgid)
                else:
                    # Shares our group -- started with a plain subprocess.run (arecord,
                    # iperf, gio, mtype), which does not set a new session. killpg here
                    # would take down the whole run, so this one is signalled by pid, in
                    # _kill_and_confirm below (which also confirms it actually died).
                    direct.append(cpid)
                signalled += 1
            except PermissionError:
                # NOT "already gone": the signal did not land. usbtest.py runs testusb
                # under `sudo -n` whenever the device node is not writable, so the process
                # actually holding the usbfs node is root-owned -- we signal the sudo
                # wrapper and get EPERM for the child. Counting it would make the caller's
                # "SIGKILLed N" banner claim a holder was cleared while it still owns the
                # probe for the next job.
                denied.append(cpid)
            except ProcessLookupError:
                pass          # already gone
            except OSError:
                pass
    # Both paths need confirming, not just the group one: a same-group arecord or mtype
    # blocked on a wedged device is in D state too, and os.kill reported success on it.
    denied += _sweep_survivors(groups)
    denied += _kill_and_confirm(direct)
    if denied:
        print(f'warning: could not kill {sorted(denied)}; they still hold whatever they '
              f'had open (probe, usbfs node) into the next job', flush=True)
    # Subtract what provably survived: `signalled` counts SIGKILLs issued, and reporting
    # those as kills next to the warning above would claim a clean sweep the same line
    # denies. The caller prints this number to the operator.
    return max(0, signalled - len(denied))


def _pgid_members(pgid: int) -> list:
    """pids still alive in `pgid`."""
    out = []
    for entry in _pids():
        try:
            stat = (entry / 'stat').read_bytes()
            if int(stat[stat.rindex(b')') + 2:].split()[2]) == pgid:
                out.append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue
    return out


def _sweep_survivors(pgids) -> list:
    """Finish off what killpg could not, and return what is still alive.

    kill(2) reports success when the signal reached AT LEAST ONE process in the group, so
    a group holding any user-owned member returns 0 even though a root-owned one was
    refused with EPERM -- measured: killpg on a group of {user sh, root sleep} raised
    nothing and left the root process running. usbtest.py runs testusb under `sudo -n`
    whenever the device node is not writable, so the actual usbfs holder is exactly that
    root-owned member: the case this cleanup exists for is the one killpg silently misses.

    So re-scan each group and signal survivors individually, escalating through sudo -n
    (the rig grants it passwordless; usbtest.py already relies on it to start these
    processes in the first place). A survivor that outlasts even that is either in D state
    -- unkillable by anyone, which is the wedge itself -- or not ours to kill; either way
    the caller must say so rather than report a clean sweep."""
    return _kill_and_confirm(pid for pgid in pgids for pid in _pgid_members(pgid))


def _kill_and_confirm(pids) -> list:
    """SIGKILL each pid, escalate to sudo on EPERM, and return those STILL alive.

    The liveness recheck is unconditional, and that is the whole point: SIGKILL against a
    task in uninterruptible sleep is merely queued -- os.kill returns success and the task
    stays alive indefinitely. A D-state flasher is the normal case here (udev makes the
    rig's device nodes writable, so the holder is usually user-owned, and our signal
    'succeeds' on it), so trusting the return value would report a clean sweep over
    exactly the process that strands the next job."""
    still = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
        except PermissionError:
            # root-owned (testusb under sudo -n): our signal never landed at all
            try:
                subprocess.run(['sudo', '-n', 'kill', '-9', str(pid)],
                               capture_output=True, timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass
        except OSError:
            continue
        # SIGKILL is ASYNCHRONOUS. The target needs a scheduling slice to die, so probing
        # immediately reports a process we just successfully killed as a survivor --
        # measured 11 of 20 ordinary `sleep` processes on this host with no grace. Poll to
        # a deadline instead: a process that is merely dying clears within milliseconds,
        # while the one this exists to find (D state, or root-owned) never will.
        deadline = time.monotonic() + CONFIRM_KILL_GRACE
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break                # ESRCH: genuinely gone
            except PermissionError:
                # EPERM says the pid EXISTS and is not ours to signal -- but a root-owned
                # ZOMBIE answers exactly the same way, so the state check has to come
                # FIRST or every successful `sudo kill` is reported as a survivor.
                try:
                    if _state(PROC / str(pid)) == 'Z':
                        break
                except (OSError, ValueError, IndexError):
                    pass
                # Genuinely alive and not ours: waiting cannot change that.
                still.append(pid)
                break
            except OSError:
                break
            try:
                # A ZOMBIE also answers kill(pid, 0): already dead, merely unreaped (init
                # takes it once the owning worker is gone). Not a survivor.
                if _state(PROC / str(pid)) == 'Z':
                    break
            except (OSError, ValueError, IndexError):
                break                # unreadable: assume gone rather than cry wolf
            if time.monotonic() >= deadline:
                still.append(pid)    # outlasted SIGKILL: D state, the real thing
                break
            time.sleep(0.02)
    return still


def kill_pool_children(pool, *extra) -> int:
    """SIGKILL the pool's worker processes themselves. Returns how many were signalled.

    Call this after a shutdown_pool() that returned False, and after
    kill_worker_children() has already dealt with what those workers spawned. A worker
    wedged in D state ignores SIGKILL, but every *other* worker dies and releases the
    descriptors it inherited -- which matters because a survivor keeps the CI runner's
    stdout/stderr pipe open, and the runner waits for EOF on it even after we exit.
    Verified: an orphaned multiprocessing worker holds that pipe and a reader never sees
    EOF, so the early exit meant to free the job slot would not take effect. The job's
    timeout-minutes still bounds the residual case where the wedged worker is itself the
    one holding the pipe."""
    signalled = 0
    for proc in _pool_procs(pool, extra):
        try:
            # Process.kill(), never a raw pid. multiprocessing's _send_signal re-checks
            # `self.returncode is None` before os.kill, so once shutdown_pool's thread has
            # reaped a worker via join() this becomes a no-op instead of signalling a pid
            # the OS may already have recycled to an unrelated process on a shared runner.
            # os.pidfd_open(proc.pid) was tried and is worse: opening by raw pid skips that
            # guard entirely, and the fd can only be bound after the pid is already stale.
            if proc is None or not proc.is_alive():
                continue
            proc.kill()
            signalled += 1
        except (OSError, AttributeError, ValueError):
            continue  # already reaped, never started, or not a real process
    return signalled


def write_timeout_report(report_dir: Path, boards, secs: int, md_name: str,
                         banner: str = '', prefix: str = '') -> None:
    """Leave a report behind when the worker pool has to be abandoned.

    map_async is all-or-nothing, so a timeout loses every per-board result: without this
    the report dir stays empty and CI shows no reason at all for the failure. Any prior
    attempt's markdown is kept below the banner."""
    # `prefix` carries a diagnosis established BEFORE the pool ran (the preflight rig
    # health verdict). The timeout aborts before accumulate_report, so without this the
    # artifact and the PR comment would show only the generic banner and lose the one
    # line that says WHY the pool never finished.
    # '\n' between them: the prefix is a blockquote ending in a single newline, and
    # Markdown lazy continuation would otherwise pull the abandonment banner INTO the
    # quote and render it as one paragraph -- swallowing the line that matters most.
    try:
        # Built INSIDE the try, not above it: the handler below is deliberately broad
        # because any escape from this function strands the runner, and a roster entry
        # without a 'name' key would raise KeyError while assembling the board list --
        # outside the try, that KeyError escaped and did exactly what the comment forbids.
        head = (prefix + '\n' if prefix else '') + (banner or (
            f'**HIL run abandoned: worker pool timed out after {secs}s.**\n\n'
            f'No per-board results could be collected for this attempt, so the '
            f'table below (if any) is from an earlier one. Boards dispatched:\n\n'
            + '\n'.join(f'- {b.get("name", "?")}' for b in boards) + '\n'))
        report_dir.mkdir(parents=True, exist_ok=True)
        md_path = report_dir / md_name
        # The prior-report read gets its own handler so it cannot take the write down with
        # it. A report from an attempt killed mid-write raises UnicodeDecodeError here -- a
        # ValueError, and prior reports always contain non-ASCII (status emoji) -- and when
        # the two shared one try that raise skipped the write entirely, leaving exactly the
        # empty report dir this function exists to prevent. Losing the old table is a
        # nicety; losing the banner is the failure.
        try:
            prior = md_path.read_text(encoding='utf-8') if md_path.is_file() else ''
        except (OSError, ValueError):
            prior = ''
        md_path.write_text(head + (f'\n{prior}' if prior else ''), encoding='utf-8')
    except Exception as e:  # noqa: BLE001
        # Deliberately broad. This is the first statement of the pool-abandon path, so ANY
        # escape skips kill_pool_children and os._exit and strands the runner. read_text on
        # a torn report raises UnicodeDecodeError -- a ValueError, not an OSError -- and a
        # prior report always contains non-ASCII (status emoji), so it is reachable.
        print(f'warning: cannot write {md_name} to {report_dir}: {e}', flush=True)
