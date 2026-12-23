#!/usr/bin/env python3
"""Извлечение малых массивов из GGUF metadata: target_layers, sliding_window_pattern."""
import struct, sys

class ArrExtractor:
    def __init__(self, path, wanted):
        self.f = open(path, 'rb')
        self.wanted = wanted  # set of keys
        self.found = {}

    def u32(self): return struct.unpack('<I', self.f.read(4))[0]
    def u64(self): return struct.unpack('<Q', self.f.read(8))[0]
    def string(self):
        n = self.u64()
        return self.f.read(n).decode('utf-8', errors='replace')

    def skip_value(self, t):
        if t == 8:
            n = self.u64(); self.f.seek(n, 1)
        elif t == 9:
            et = self.u32(); cnt = self.u64()
            if et == 8:
                for _ in range(cnt):
                    ln = self.u64(); self.f.seek(ln, 1)
            else:
                sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(et)
                if sz is None: raise RuntimeError(f'bad elem type {et}')
                self.f.seek(cnt * sz, 1)
            return ('array', et, cnt)
        else:
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
            self.f.seek(sz, 1)
            return ('scalar', t)

    def read_array(self, et, cnt):
        fmt = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}[et]
        sz = struct.calcsize(fmt)
        return [struct.unpack(fmt, self.f.read(sz))[0] for _ in range(cnt)]

    def parse(self):
        assert self.f.read(4) == b'GGUF'
        self.u32()  # version
        self.u64()  # tensors
        n_kv = self.u64()
        for _ in range(n_kv):
            key = self.string()
            t = self.u32()
            if key in self.wanted and t == 9:
                et = self.u32(); cnt = self.u64()
                self.found[key] = self.read_array(et, cnt)
            else:
                self.skip_value(t)
        self.f.close()

MDIR = '/home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B'

# основная модель: sliding_window_pattern (52 bool)
e = ArrExtractor(f'{MDIR}/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
                 {'muse-glimmer.attention.sliding_window_pattern'})
e.parse()
swa = e.found.get('muse-glimmer.attention.sliding_window_pattern', [])
print('=== muse-glimmer.attention.sliding_window_pattern (52 слоя) ===')
print('значения:', swa)
swa_layers = [i for i, v in enumerate(swa) if v]
glob_layers = [i for i, v in enumerate(swa) if not v]
print(f'SWA-слоёв (True): {len(swa_layers)} -> {swa_layers}')
print(f'Global-слоёв (False): {len(glob_layers)} -> {glob_layers}')
# паттерн чередования
if swa:
    pat = ''.join('S' if v else 'G' for v in swa)
    print(f'паттерн (S=sliding, G=global): {pat}')

print()
# драфтер: target_layers + sliding_window_pattern
e2 = ArrExtractor(f'{MDIR}/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
                  {'dflash.target_layers', 'dflash.attention.sliding_window_pattern'})
e2.parse()
tl = e2.found.get('dflash.target_layers', [])
dswa = e2.found.get('dflash.attention.sliding_window_pattern', [])
print('=== dflash.target_layers (5 значений) ===')
print('значения:', tl)
print('=== dflash.attention.sliding_window_pattern (5 слоёв) ===')
print('значения:', dswa)
print('паттерн:', ''.join('S' if v else 'G' for v in dswa))