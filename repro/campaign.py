"""Launch and monitor three complete repeats per benchmark, all under tmux."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from repro.aggregate import static_run, summarize_static, summarize_android_world
from repro.report import summarize as summarize_category

ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def wait_session(session):
    while True:
        state = subprocess.check_output(
            ['tmux', 'display-message', '-p', '-t', session,
             '#{pane_dead} #{pane_dead_status}'], text=True).strip().split()
        if state[0] == '1':
            if len(state) != 2 or state[1] != '0':
                raise RuntimeError(f'Tmux job failed: {session}, exit {state[1:]}')
            return
        time.sleep(10)


def resume_state(output):
    """Reuse recorded Android jobs, including a job still running in tmux."""
    campaign = json.loads((output / 'campaign.json').read_text())
    if campaign['status'] == 'completed':
        raise ValueError('This campaign is already complete')
    if 'static' in campaign['benchmarks']:
        raise ValueError('Resume supports Android campaigns; use --reuse-static for static runs')
    device_images = set()
    seen = set()
    for job in campaign['jobs']:
        session = job['session']
        path = Path(job['results']).resolve()
        expected = ROOT / '.repro/jobs' / session / 'results'
        if session in seen or path != expected.resolve() or not path.is_relative_to(ROOT / '.repro/jobs'):
            raise ValueError('Invalid or duplicate recorded job')
        seen.add(session)
        recorded_image = json.loads((path.parent / 'image.json').read_text())[0]['Id']
        if recorded_image != campaign['image']:
            raise ValueError('Recorded job uses a different evaluation image')
        device_images.add(json.loads((path.parent / 'emulator-image.json').read_text())[0]['Id'])
    if campaign.get('emulator_image'):
        device_images.add(campaign['emulator_image'])
    if len(device_images) != 1:
        raise ValueError('Cannot determine one recorded emulator image for resumption')
    campaign['emulator_image'] = device_images.pop()
    campaign.setdefault('coordinator_restarts', []).append(dict(
        previous_status=campaign['status'], previous_error=campaign.pop('error', None),
        resumed_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    campaign['status'] = 'running'
    return campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', nargs='+', choices=['static', 'android-world', 'category'],
                        default=['static', 'android-world', 'category'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--image', default='appgen-aaai27:local')
    parser.add_argument('--emulator-image', default='appgen-aaai27-emulator:local')
    parser.add_argument('--wait-session', action='append', default=[])
    parser.add_argument('--reuse-static', action='append', default=[], type=Path,
                        help='Count a completed full run toward the required three; may repeat')
    parser.add_argument('--resume', action='store_true',
                        help='Resume an Android campaign using its recorded jobs and image identities')
    args = parser.parse_args()
    if not os.environ.get('TMUX'):
        parser.error('Start campaigns with bash repro/run.sh campaign so they survive disconnects')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'coordinator.lock').open('a') as coordinator_lock:
        try:
            fcntl.flock(coordinator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another coordinator is already running for this campaign') from None
        run_campaign(args, output)


def run_campaign(args, output):
    previous = resume_state(output) if args.resume else None
    if not args.resume and (output / 'campaign.json').exists():
        raise FileExistsError('Choose a new campaign directory')
    if previous is not None:
        args.benchmarks = previous['benchmarks']
        args.image = previous['image']
        args.emulator_image = previous['emulator_image']
    # A tag may change while packaging continues. All jobs in this campaign use
    # the resolved immutable local image identity.
    image = subprocess.check_output(['docker', 'image', 'inspect', args.image,
                                     '--format', '{{.Id}}'], text=True).strip()
    environment = os.environ.copy()
    environment['APPGEN_IMAGE'] = image
    if any(kind != 'static' for kind in args.benchmarks):
        environment['APPGEN_EMULATOR_IMAGE'] = subprocess.check_output(
            ['docker', 'image', 'inspect', args.emulator_image, '--format', '{{.Id}}'],
            text=True).strip()
    campaign = previous or dict(status='running', repetitions=3, image=image,
                    benchmarks=args.benchmarks, jobs=[], summaries={})
    if environment.get('APPGEN_EMULATOR_IMAGE'):
        campaign['emulator_image'] = environment['APPGEN_EMULATOR_IMAGE']
    recorded_jobs = list(campaign['jobs'])
    save(output / 'campaign.json', campaign)

    def launch(mode, *arguments):
        if recorded_jobs:
            job = recorded_jobs.pop(0)
            if job['mode'] != mode or list(job['arguments']) != list(arguments):
                raise ValueError('Recorded jobs do not match the requested campaign order')
            print(f'Reusing recorded job: {job["session"]}', flush=True)
            wait_session(job['session'])
            return Path(job['results'])
        message = subprocess.check_output(['bash', str(ROOT / 'repro/run.sh'), mode, *arguments],
                                          cwd=ROOT, env=environment, text=True)
        print(message, flush=True)
        session = next(line.removeprefix('Session: ') for line in message.splitlines()
                       if line.startswith('Session: '))
        path = ROOT / '.repro/jobs' / session / 'results'
        campaign['jobs'].append(dict(session=session, mode=mode, arguments=arguments, results=str(path)))
        save(output / 'campaign.json', campaign)
        wait_session(session)
        return path

    try:
        for session in args.wait_session:
            print(f'Waiting for {session}', flush=True)
            wait_session(session)
        if 'static' in args.benchmarks:
            release = json.loads((ROOT / 'repro/release.json').read_text())
            runs = {suite: [] for suite in release['static_suites']}
            for path in args.reuse_static:
                _, contract, _ = static_run(path)
                runs[contract['suite']].append(path.resolve())
            for suite, paths in runs.items():
                if len(paths) > 3 or len(set(paths)) != len(paths):
                    raise ValueError('Reused runs must be distinct and count toward three total')
                while len(paths) < 3:
                    paths.append(launch('static', '--suite', suite) / 'evaluation')
                result = summarize_static(paths)
                save(output / f'{suite}.json', result)
                campaign['summaries'][suite] = result
                save(output / 'campaign.json', campaign)
        if 'android-world' in args.benchmarks:
            # Seed 30 fixes the seeded task arguments. The archived folder
            # creation task's wall-clock name is recorded by the aggregator.
            paths = [launch('android-world') / 'evaluation' for _ in range(3)]
            result = summarize_android_world(paths)
            save(output / 'android-world.json', result)
            campaign['summaries']['android-world'] = result
            save(output / 'campaign.json', campaign)
        if 'category' in args.benchmarks:
            # One invocation already performs the archived seeds 30, 31, 32.
            path = launch('category')
            result = summarize_category([path / f'repeat-{i}' for i in (1, 2, 3)])
            save(output / 'category.json', result)
            campaign['summaries']['category'] = result
        if recorded_jobs:
            raise ValueError('Recorded jobs remain outside the requested campaign')
        campaign['status'] = 'completed'
    except BaseException as exc:
        campaign.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save(output / 'campaign.json', campaign)


if __name__ == '__main__':
    main()
