import zipfile
import xml.etree.ElementTree as ET
import os

path = 'Documents/Project proposal draft IT22207340.docx'
if os.path.exists(path):
    try:
        with zipfile.ZipFile(path) as z:
            with z.open('word/document.xml') as f:
                tree = ET.parse(f)
                root = tree.getroot()
                # Docx namespaces
                ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                text = []
                for p in root.findall('.//w:p', ns):
                    for t in p.findall('.//w:t', ns):
                        if t.text:
                            text.append(t.text)
                print('\n'.join(text))
    except Exception as e:
        print(f"Error: {e}")
else:
    print('File not found')
