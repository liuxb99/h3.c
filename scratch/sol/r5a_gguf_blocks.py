import json, re
ts = json.load(open('scratch/r5a_gguf_tensor_infos.json'))
bs = set()
for t in ts:
    m = re.match(r'model\.diffusion_model\.blocks\.(\d+)\.', t['name'])
    if m: bs.add(int(m.group(1)))
print('GGUF blocks:', min(bs), max(bs), 'count', len(bs))
print('adaln t_table:', [t for t in ts if 'adaln_t_table' in t['name']])
print('blk0 adaln:', [ (t['name'],t['dims'],t['type'],t['offset']) for t in ts if t['name'].startswith('model.diffusion_model.blocks.0.adaln')])
print('final_layer adaln:', [ (t['name'],t['dims'],t['type']) for t in ts if t['name'].startswith('model.diffusion_model.final_layer')])
print('time_embedder keys:', [t['name'] for t in ts if 'time_embedder' in t['name']])
