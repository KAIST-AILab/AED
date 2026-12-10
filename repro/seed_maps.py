"""Install verified CoMaps overview maps before creating the app baseline."""
import json
from pathlib import Path
import re
import subprocess

from repro.fetch import sha256


def main():
    records = json.loads(Path('/app/repro/comaps-assets.lock.json').read_text())
    adb = ['/opt/android/platform-tools/adb', '-P', '5037', '-s', 'emulator-5554']
    def command(*args):
        return subprocess.check_output([*adb, *args], text=True, timeout=120).strip()
    package = 'app.comaps.fdroid'
    command('shell', 'am', 'force-stop', package)
    app_dir = '/data/data/' + package
    owner = command('shell', 'stat', '-c', '%u:%g', app_dir)
    if not re.fullmatch(r'\d+:\d+', owner):
        raise RuntimeError('Could not determine the CoMaps app data owner')
    for record in records:
        source = Path('/opt/comaps-assets') / record['filename']
        if sha256(source) != record['sha256']:
            raise ValueError('CoMaps map fixture changed')
        directory = f"{app_dir}/files/{record['map_version']}"
        destination = directory + '/' + record['filename']
        command('shell', 'mkdir', '-p', directory)
        command('shell', 'chown', owner, app_dir + '/files')
        command('shell', 'chmod', '700', app_dir + '/files')
        command('push', str(source), destination)
        command('shell', 'chown', '-R', owner, directory)
        command('shell', 'chmod', '644', destination)
        command('shell', 'restorecon', '-R', app_dir + '/files')
        if command('shell', 'sha256sum', destination).split()[0] != record['sha256']:
            raise ValueError('Device map fixture checksum differs from the release lock')
    Path('/results/comaps-map-fixtures.json').write_text(json.dumps(records, indent=2))
    print('Verified CoMaps overview maps installed before onboarding', flush=True)


if __name__ == '__main__':
    main()
