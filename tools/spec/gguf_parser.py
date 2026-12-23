#!/usr/bin/env python3
"""GGUF metadata + tensor table parser (no weight download).
Reads KV metadata pairs and tensor info section from GGUF files."""
import struct, json, sys

GGUF_TYPES = {
    0: ('u8', 1), 1: ('i8', 1), 2: ('u16', 2), 3: ('i16', 2),
    4: ('u32', 4), 5: ('i32', 4), 6: ('f32', 4), 7: ('bool', 1),
    8: ('str', None), 9: ('array', None), 10: ('u64', 8), 11: ('i64', 8), 12: ('f64', 8),
}
DTYPE_NAMES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',7:'Q8_0',8:'Q8_1',
               10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',
               15:'IQ2_XXS',16:'IQ2_XS',17:'IQ3_XXS',18:'IQ1_S',19:'IQ4_NL',
               20:'IQ3_S',21:'IQ3_XS',22:'IQ3_XXS2',23:'IQ2_S',24:'IQ2_XS2',
               25:'IQ4_KS',26:'IQ4_KSS',27:'IQ2_KS',28:'IQ2_KSS',
               29:'Q4_0_4_4',30:'Q4_0_4_8',31:'Q4_0_8_8',
               32:'IQ4_XS',34:'F32_BE'}

class GGUFParser:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.meta = {}
        self.meta_arrays = {}
        self.tensors = []

    def u8(self): return struct.unpack('<B', self.f.read(1))[0]
    def u16(self): return struct.unpack('<H', self.f.read(2))[0]
    def u32(self): return struct.unpack('<I', self.f.read(4))[0]
    def u64(self): return struct.unpack('<Q', self.f.read(8))[0]
    def i8(self): return struct.unpack('<b', self.f.read(1))[0]
    def i16(self): return struct.unpack('<h', self.f.read(2))[0]
    def i32(self): return struct.unpack('<i', self.f.read(4))[0]
    def i64(self): return struct.unpack('<q', self.f.read(8))[0]
    def f32(self): return struct.unpack('<f', self.f.read(4))[0]
    def f64(self): return struct.unpack('<d', self.f.read(8))[0]
    def string(self):
        n = self.u64()
        return self.f.read(n).decode('utf-8', errors='replace')

    def read_value(self, t):
        if t == 8:  # string
            return self.string()
        if t == 9:  # array
            et = self.u32(); cnt = self.u64()
            # skip array data (can be huge: tokenizer vocab)
            if et == 8:  # array of strings: read lengths then skip
                for _ in range(min(cnt, 1000000)):
                    ln = self.u64()
                    if _ < 100: self.f.read(ln)  # keep first 100 strings
                    else: self.f.seek(ln, 1)
            else:
                sz = GGUF_TYPES.get(et, ('?', 0))[1]
                if sz: self.f.seek(cnt * sz, 1)
                else: raise RuntimeError('unknown array elem type')
            return f'<array type={et} count={cnt}>'
        name, sz = GGUF_TYPES[t]
        return {'u8':self.u8,'i8':self.i8,'u16':self.u16,'i16':self.i16,
                'u32':self.u32,'i32':self.i32,'u64':self.u64,'i64':self.i64,
                'f32':self.f32,'f64':self.f64,'bool':self.u8}[name]()

    def parse(self):
        magic = self.f.read(4)
        assert magic == b'GGUF', f'bad magic {magic}'
        version = self.u32()
        n_tensors = self.u64()
        n_kv = self.u64()
        print(f'## {self.f.name}', file=sys.stderr)
        print(f'gguf_version={version} tensors={n_tensors} kv_pairs={n_kv}', file=sys.stderr)
        for _ in range(n_kv):
            key = self.string()
            t = self.u32()
            try:
                val = self.read_value(t)
            except Exception as e:
                val = f'<parse_error: {e}>'
            if isinstance(val, str) and val.startswith('<array'):
                self.meta_arrays[key] = val
            else:
                self.meta[key] = val
        # tensor info section
        for i in range(n_tensors):
            name = self.string()
            ndim = self.u32()
            dims = [self.u64() for _ in range(ndim)]
            dtype = self.u32()
            offset = self.u64()
            self.tensors.append({'name': name, 'dims': dims,
                                 'dtype': DTYPE_NAMES.get(dtype, f'type{dtype}'),
                                 'offset': offset})
        self.f.close()
        return version, n_tensors

if __name__ == '__main__':
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    p = GGUFParser(path)
    ver, nt = p.parse()
    result = {
        'file': path, 'gguf_version': ver, 'n_tensors': nt,
        'metadata': p.meta, 'metadata_arrays': p.meta_arrays,
        'tensors': p.tensors,
    }
    if out:
        with open(out, 'w') as fh:
            json.dump(result, fh, indent=1, ensure_ascii=False)
        print(f'saved -> {out} ({nt} tensors)', file=sys.stderr)
    else:
        print(json.dumps(result, indent=1, ensure_ascii=False))