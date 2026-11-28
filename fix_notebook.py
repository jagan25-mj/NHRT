import json
with open('kaggle_nhrt_further_steps.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        for i, line in enumerate(cell['source']):
            if '!git clone' in line and 'Already cloned' in line:
                cell['source'][i] = '!rm -rf /kaggle/working/NHRT\n'
                cell['source'].insert(i+1, '!git clone https://github.com/jagan25-mj/NHRT.git /kaggle/working/NHRT\n')
                break

with open('kaggle_nhrt_further_steps.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
