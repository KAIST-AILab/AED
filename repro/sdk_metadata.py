"""Register manually extracted, pinned SDK archives with avdmanager."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def register(root):
    root = Path(root)
    for directory, package, description in (
        ('emulator', 'emulator', 'Android Emulator'),
        ('platform-tools', 'platform-tools', 'Android SDK Platform-Tools'),
        ('cmdline-tools/latest', 'cmdline-tools;latest', 'Android SDK Command-line Tools'),
    ):
        location = root / directory
        properties = dict(line.split('=', 1) for line in
                          (location / 'source.properties').read_text().splitlines() if '=' in line)
        parts = [int(part) for part in properties['Pkg.Revision'].split('.')]
        document = ET.Element('repo:repository', {
            'xmlns:repo': 'http://schemas.android.com/repository/android/common/02',
            'xmlns:generic': 'http://schemas.android.com/repository/android/generic/02',
            'xmlns:xsi': 'http://www.w3.org/2001/XMLSchema-instance',
        })
        local = ET.SubElement(document, 'localPackage', path=package, obsolete='false')
        ET.SubElement(local, 'type-details', {'xsi:type': 'generic:genericDetailsType'})
        revision = ET.SubElement(local, 'revision')
        for key, value in zip(('major', 'minor', 'micro'), parts):
            ET.SubElement(revision, key).text = str(value)
        ET.SubElement(local, 'display-name').text = description
        ET.ElementTree(document).write(location / 'package.xml', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    register(sys.argv[1])
