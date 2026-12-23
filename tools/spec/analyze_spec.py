#!/usr/bin/env python3
"""Структурированная сводка по Muse-Glimmer-1.5-30B + DFlash-2 drafter
из локальных GGUF-метаданных (источник: Strata-data/models/Muse-Glimmer-1.5-30B)."""
import json, re, sys
from collections import Counter, OrderedDict

def load(p):
    with open(p) as f:
        return json.load(f)

main = load('main_model.gguf.json')
dfl  = load('dflash.gguf.json')

def fmt_shape(dims):
    return '×'.join(str(d) for d in dims)

def tensor_patterns(tensors):
    """Группирует имена тензоров в паттерны: заменяет номера слоёв на {N}."""
    pats = OrderedDict()
    for t in tensors:
        n = re.sub(r'\.\d+\.', '.{N}.', t['name'])
        n = re.sub(r'\.\d+$', '.{N}', n)
        key = (n, tuple(t['dims']), t['dtype'])
        pats.setdefault(key, []).append(t['name'])
    return pats

print('=' * 78)
print('MUSE-GLIMMER-1.5-30B — ОСНОВНАЯ МОДЕЛЬ (локальный GGUF, UD-Q4_K_XL)')
print('=' * 78)
m = main['metadata']
arch_keys = [k for k in m if any(s in k for s in
    ('block_count','embedding_length','attention','rope','feed_forward',
     'layer_norm','vocab','context_length','architecture','name','file_type',
     'quantization','description','general','token','position','norm','head',
     'swa','sliding','window','mrope','interleav','alt','sparse','mtp','depth'))]
print('\n--- КЛЮЧЕВЫЕ ГИПЕРПАРАМЕТРЫ (GGUF metadata) ---')
for k in sorted(m):
    v = m[k]
    vs = str(v)
    if len(vs) > 120: vs = vs[:120] + '…'
    print(f'  {k} = {vs}')
if main.get('metadata_arrays'):
    print('\n--- МАССИВЫ В МЕТАДАННЫХ (пропущены, только счётчики) ---')
    for k, v in main['metadata_arrays'].items():
        print(f'  {k} = {v}')

print('\n--- ТИПЫ ТЕНЗОРОВ (основная модель) ---')
dt = Counter(t['dtype'] for t in main['tensors'])
for d, c in dt.most_common():
    print(f'  {d}: {c} шт.')

print('\n--- ПАТТЕРНЫ ИМЁН ТЕНЗОРОВ (основная модель, {N} = номер слоя) ---')
pats = tensor_patterns(main['tensors'])
for (name, dims, dtype), names in pats.items():
    ex = names[0]
    print(f'  {name:<62} {fmt_shape(dims):<22} {dtype:<8} x{len(names)}')

print()
print('=' * 78)
print('DFLASH-2 ДРАФТЕР (локальный GGUF, Q4_K_M, --spec-draft-n-max 6)')
print('=' * 78)
d = dfl['metadata']
print('\n--- КЛЮЧЕВЫЕ ГИПЕРПАРАМЕТРЫ (GGUF metadata) ---')
for k in sorted(d):
    v = d[k]
    vs = str(v)
    if len(vs) > 120: vs = vs[:120] + '…'
    print(f'  {k} = {vs}')
if dfl.get('metadata_arrays'):
    print('\n--- МАССИВЫ В МЕТАДАННЫХ ---')
    for k, v in dfl['metadata_arrays'].items():
        print(f'  {k} = {v}')

print('\n--- ТИПЫ ТЕНЗОРОВ (драфтер) ---')
dt = Counter(t['dtype'] for t in dfl['tensors'])
for dd, c in dt.most_common():
    print(f'  {dd}: {c} шт.')

print('\n--- ПАТТЕРНЫ ИМЁН ТЕНЗОРОВ (драфтер) ---')
pats = tensor_patterns(dfl['tensors'])
for (name, dims, dtype), names in pats.items():
    print(f'  {name:<62} {fmt_shape(dims):<22} {dtype:<8} x{len(names)}')

print()
print('=' * 78)
print('СВЯЗЬ ДРАФТЕРА С ОСНОВНОЙ МОДЕЛЬЮ')
print('=' * 78)
# какие имена тензоров есть у обоих — пересечение
main_names = set(t['name'] for t in main['tensors'])
dfl_names  = set(t['name'] for t in dfl['tensors'])
shared = main_names & dfl_names
print(f'общих имён тензоров с основной моделью: {len(shared)}')
for s in sorted(shared)[:40]:
    print(f'  {s}')