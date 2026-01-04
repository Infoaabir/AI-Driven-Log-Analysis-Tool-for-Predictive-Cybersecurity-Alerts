import zipfile
import xml.etree.ElementTree as ET
import os

def extract(path):
    if os.path.exists(path):
        try:
            with zipfile.ZipFile(path) as z:
                with z.open('word/document.xml') as f:
                    tree = ET.parse(f)
                    root = tree.getroot()
                    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                    text = []
                    for p in root.findall('.//w:p', ns):
                        para_text = ""
                        for t in p.findall('.//w:t', ns):
                            if t.text:
                                para_text += t.text
                        if para_text:
                            text.append(para_text)
                    return '\n'.join(text)
        except Exception as e:
            return f"Error: {e}"
    else:
        return 'File not found'

if __name__ == "__main__":
    content = extract('Documents/lit.docx')
    with open('Documents/lit_text.txt', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Extracted to Documents/lit_text.txt")
