import sys, pandas as pd
from load import load
from detect import detect
D = sys.argv[1]; O = sys.argv[2]
for name, f in [('haneda','羽田10分値.zip'), ('narita','成田10分値.zip')]:
    df = load(f'{D}/{f}')
    ev = detect(df)
    df.to_pickle(f'{O}/{name}_clean.pkl')
    ev.to_csv(f'{O}/{name}_events.csv', index=False)
    print(name, df.index.min(), df.index.max(), 'events', len(ev), 'per year', round(len(ev)/((df.index.max()-df.index.min()).days/365.25),1))
