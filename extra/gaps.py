"""Which names account for the errors at the random assignment's uncovered coordinates?"""
from pathlib import Path
import gzip,json,sys,collections
from sparse_data import inputs
from next36data import ev
def trace(root):
    for sd in range(8900,8904):
        x=inputs(sd)['R0']
        demos=collections.Counter((t['tag'],t['swap'])for t in x if t['cross']and t['x']!=t['y'])
        tests=[q for q in ev(sd)if q['new']]
        for method in ['R0','M0']:
            path=root/'sparse'/f'S{sd}_{method}.gz'
            if not path.exists() and len(sys.argv)>1:continue
            r=json.loads(gzip.decompress(path.read_bytes()))
            events=collections.Counter()
            for side in [0,1]:
                for q,answer in zip(tests,r['field'][str(2*side)]['text']):
                    gold=str(((q['x'],q['y'])[q['i']%2]+q['op'])%10)
                    key=(q['tag'],side)
                    if not demos[key]:events[key]+=int(answer[0]!=gold)
            print(sd,method,'errors per 30 calls inside random gaps',sorted(events.items()))
if __name__=='__main__':trace(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).resolve().parent)
