"""Install only the ten pinned category APKs on the private Android device."""
import json
from pathlib import Path
import re
import subprocess

from repro.fetch import sha256


def main():
    records = json.loads(Path('/app/repro/apks.lock.json').read_text())
    if len(records) != 10:
        raise ValueError('Expected exactly ten category APKs')
    adb = ['/opt/android/platform-tools/adb', '-P', '5037', '-s', 'emulator-5554']
    for record in records:
        path = Path('/app/third_party_apks') / record['filename']
        if sha256(path) != record['sha256']:
            raise ValueError('Category APK differs from its lock: ' + record['filename'])
        print('Installing ' + record['package'], flush=True)
        subprocess.run([*adb, 'install', '--no-streaming', '-r', str(path)], check=True, timeout=300)
        info = subprocess.check_output([*adb, 'shell', 'dumpsys', 'package', record['package']],
                                       text=True, timeout=60)
        code = re.search(r'versionCode=(\d+)', info)
        if code is None or int(code[1]) != record['version_code']:
            raise ValueError('Installed package version mismatch: ' + record['package'])


if __name__ == '__main__':
    main()
