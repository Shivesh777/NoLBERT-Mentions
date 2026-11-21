#!/usr/bin/env python3
"""Download the Capital IQ earnings-call transcripts from WRDS (needs your own WRDS subscription to Capital IQ).

Writes into the folder you run it from (or NM_WORKSPACE if set):
    data/ciq_transcript_detail_all_versions.parquet   every version of every earnings-call transcript
    data/ciq_transcript_list.parquet                  one transcript per (company, event), GVKEY attached
    data/ciq_company_info.parquet                     country and industry of each company
    data/raw/ciq_components/<year>/part_XXXX.parquet  speaker turns (text, speaker name/type, component type)
plus a stratified sample downloaded first (data/sample_ids.parquet), zstd compression, a disk guard and a log
(data/download_log.txt).

Run it in your own terminal; WRDS asks for your password (unless ~/.pgpass has it) and a Duo approval:
    python -m pip install wrds pandas pyarrow        # once
    cd workspace                                       # the folder that holds NoLBERT-Mentions/
    python NoLBERT-Mentions/build/wrds/1_download_ciq_transcripts.py --username YOUR_WRDS_ID
Ctrl-C is safe at any point; re-run the same command to resume (finished parts are skipped, metadata is reused).

Stages: A metadata (minutes) -> B text sample: 250 US + 100 other calls a year plus every call of ten large
US firms (about 10-20 min) -> C full text, newest year first, --scope us (default) or all; stops when the disk
has less than --min-free-gb free. --build-fulltext also writes one full-text file per call (data/ciq_fulltext/).
Nothing here goes to any API or cloud service: the data stay on your machine. The transcripts are licensed:
never commit them or anything built from them.
"""
import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import wrds
except ImportError as e:
    sys.exit(f'{e}\nInstall once with:  python3 -m pip install wrds pandas pyarrow')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--username', default='', help='WRDS username (asked for if not given)')
ap.add_argument('--start-year', type=int, default=2000)
ap.add_argument('--end-year', type=int, default=2026)
ap.add_argument('--sample-us', type=int, default=250, help='random US calls per year in the first-look sample')
ap.add_argument('--sample-other', type=int, default=100, help='random non-US calls per year in the sample')
ap.add_argument('--scope', choices=['us', 'all', 'none'], default='us', help='stage C: which calls to download in full')
ap.add_argument('--min-free-gb', type=float, default=4.0, help='stop downloading below this much free disk')
ap.add_argument('--refresh-metadata', action='store_true', help='re-pull the metadata even if it is on disk')
ap.add_argument('--build-fulltext', action='store_true', help='write one full-text file per call after the download')
ap.add_argument('--extra-companies', default='', help='file of Capital IQ companyids (one per line) whose calls stage C '
                'also downloads in full, whatever the scope (e.g. the non-US Kalshi firms for NoLBERT-Mentions)')
args = ap.parse_args()

PROJECT_DIR = os.path.abspath(os.environ.get('NM_WORKSPACE') or os.getcwd())   # the workspace folder
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
COMPONENT_DIR = os.path.join(DATA_DIR, 'raw', 'ciq_components')
FULLTEXT_DIR = os.path.join(DATA_DIR, 'ciq_fulltext')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
for d in [DATA_DIR, COMPONENT_DIR, FULLTEXT_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)
DETAIL_PATH = os.path.join(DATA_DIR, 'ciq_transcript_detail_all_versions.parquet')
LIST_PATH = os.path.join(DATA_DIR, 'ciq_transcript_list.parquet')
INFO_PATH = os.path.join(DATA_DIR, 'ciq_company_info.parquet')
SAMPLE_PATH = os.path.join(DATA_DIR, 'sample_ids.parquet')
SIZE_PATH = os.path.join(DATA_DIR, 'size_estimate.csv')
LOG_PATH = os.path.join(DATA_DIR, 'download_log.txt')

EVENT_TYPE_IDS = [48]           # CIQ key development event type 48 = Earnings Calls
TRANSCRIPTS_PER_QUERY = 1000    # transcripts per component query / parquet part
SHOWCASE = {                    # every call of these firms goes into the sample (examples and firm timelines)
    'NVIDIA': r'^nvidia corp', 'Apple': r'^apple inc\.?$', 'Microsoft': r'^microsoft corp',
    'Amazon': r'^amazon\.com', 'Alphabet': r'^(?:alphabet inc|google inc)', 'Meta': r'^(?:meta platforms|facebook),? inc',
    'Tesla': r'^tesla(?:,? inc| motors)', 'JPMorgan': r'^jpmorgan chase', 'Walmart': r'^wal-?mart (?:inc|stores)',
    'Netflix': r'^netflix',
}


def log(*parts):
    msg = time.strftime('%Y-%m-%d %H:%M:%S  ') + ' '.join(str(p) for p in parts)
    print(msg, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(msg + '\n')


def free_gb():
    return shutil.disk_usage(DATA_DIR).free / 1e9


def first_line(e):
    return (str(e).strip().splitlines() or [''])[0][:200]


db = None


def connect():
    global db
    log('Connecting to WRDS: type your password if asked, then approve the Duo push on your phone.')
    db = wrds.Connection(wrds_username=args.username) if args.username else wrds.Connection()
    log('Connected.')


def ensure_connection():
    # WRDS drops idle connections; reconnect (approve the Duo push again) if this one has gone stale
    try:
        db.raw_sql('select 1')
    except Exception:
        try:
            db.close()
        except Exception:
            pass
        connect()


def try_sql(name, sql):
    try:
        ensure_connection()
        df = db.raw_sql(sql)
        log(f'  {name}: {len(df):,} rows')
        return df
    except Exception as e:
        log(f'  {name}: not available ({first_line(e)})')
        return None


def save(df, path):
    df.to_parquet(path + '.tmp', index=False, compression='zstd')
    os.replace(path + '.tmp', path)


log('=' * 100)
log(f'Start. Free disk {free_gb():.1f} GB. Args: {vars(args)}')
connect()


def has_table(lib, table):
    try:
        return table in db.list_tables(library=lib)
    except Exception:
        return False


LIB = next((lib for lib in ['ciq_transcripts', 'ciq'] if has_table(lib, 'wrds_transcript_detail')), None)
if LIB is None:
    sys.exit('wrds_transcript_detail not found in ciq_transcripts or ciq; check your WRDS subscription to Capital IQ Transcripts')
log('Using library:', LIB)
event_ids = ','.join(str(int(x)) for x in EVENT_TYPE_IDS)

# ---------------------------------------------------------------- A. metadata + company info
if os.path.exists(LIST_PATH) and os.path.exists(INFO_PATH) and not args.refresh_metadata:
    log('A. Metadata already on disk: reusing it (--refresh-metadata to pull it again).')
    transcripts = pd.read_parquet(LIST_PATH)
    info = pd.read_parquet(INFO_PATH)
else:
    t0 = time.time()
    log('A. Metadata. Event types in the transcript data:')
    et = try_sql('event types', f'''select keydeveventtypeid, keydeveventtypename, count(*) as n_transcripts
                                   from {LIB}.wrds_transcript_detail group by 1, 2 order by 3 desc''')
    if et is not None:
        et.to_csv(os.path.join(DATA_DIR, 'event_types.csv'), index=False)
        log('\n' + et.head(8).to_string(index=False))

    ensure_connection()
    detail = db.raw_sql(f'''
        select *
        from {LIB}.wrds_transcript_detail
        where keydeveventtypeid in ({event_ids})
          and mostimportantdateutc between '{args.start_year}-01-01' and '{args.end_year}-12-31'
    ''')
    detail['mostimportantdateutc'] = pd.to_datetime(detail['mostimportantdateutc'])
    detail['transcriptcreationdate_utc'] = pd.to_datetime(detail['transcriptcreationdate_utc'])
    detail['year'] = detail['mostimportantdateutc'].dt.year
    save(detail, DETAIL_PATH)
    log(f'  all versions: {detail.shape[0]:,} rows x {detail.shape[1]} columns ({time.time() - t0:.0f} s)')

    # one transcript per (company, event)
    VERSION_RANK = {'Audited Copy': 4, 'SA Audited Copy': 4,
                    'Proofed Copy': 3, 'SA Proofed Copy': 3,
                    'Edited Copy': 2, 'SA Edited Copy': 2,
                    'EV Copy': 1,
                    'Spellchecked Copy': 0, 'SA Spellchecked Copy': 0, 'AI Preliminary Copy': 0}
    detail['created_utc'] = pd.to_datetime(detail['transcriptcreationdate_utc'].astype(str) + ' ' +
                                           detail['transcriptcreationtime_utc'].astype(str), errors='coerce')
    detail['created_utc'] = detail['created_utc'].fillna(detail['transcriptcreationdate_utc'])
    detail['is_final'] = detail['transcriptpresentationtypename'].eq('Final')
    detail['version_rank'] = detail['transcriptcollectiontypename'].map(VERSION_RANK)
    unknown = detail.loc[detail['version_rank'].isna(), 'transcriptcollectiontypename'].unique()
    if len(unknown):
        log('  collection types not in VERSION_RANK (ranked lowest):', list(unknown))
    detail['version_rank'] = detail['version_rank'].fillna(-1)
    detail['n_versions'] = detail.groupby(['companyid', 'keydevid'])['transcriptid'].transform('size')
    transcripts = (detail.sort_values(['companyid', 'keydevid', 'is_final', 'version_rank', 'created_utc', 'transcriptid'])
                         .drop_duplicates(['companyid', 'keydevid'], keep='last')
                         .reset_index(drop=True))
    log(f'  {len(detail):,} versions -> {len(transcripts):,} calls; {transcripts["transcriptid"].nunique():,} unique transcriptids; '
        f'{transcripts["companyid"].nunique():,} companies')
    del detail

    # GVKEY (Compustat link)
    ensure_connection()
    gv = db.raw_sql('select companyid, gvkey, startdate, enddate from ciq.wrds_gvkey')
    gv['startdate'] = pd.to_datetime(gv['startdate'], errors='coerce')
    gv['enddate'] = pd.to_datetime(gv['enddate'], errors='coerce')
    m = transcripts[['transcriptid', 'companyid', 'mostimportantdateutc']].merge(gv, on='companyid', how='inner')
    valid = ((m['startdate'].isna() | (m['mostimportantdateutc'] >= m['startdate'])) &
             (m['enddate'].isna() | (m['mostimportantdateutc'] <= m['enddate'])))
    m = m[valid].drop_duplicates(['transcriptid', 'companyid'])
    transcripts = transcripts.drop(columns='gvkey', errors='ignore')
    transcripts = transcripts.merge(m[['transcriptid', 'companyid', 'gvkey']], on=['transcriptid', 'companyid'], how='left')
    log(f'  GVKEY matched for {transcripts["gvkey"].notna().mean():.1%} of calls')
    save(transcripts, LIST_PATH)

    # company country and industry (added): CIQ company file first, Compustat as a fallback
    log('  company info:')
    cid_sub = f'select distinct companyid from {LIB}.wrds_transcript_detail where keydeveventtypeid in ({event_ids})'
    cq = try_sql('ciq.ciqcompany', f'select * from ciq.ciqcompany where companyid in ({cid_sub})')
    geo = try_sql('ciq.ciqcountrygeo', 'select * from ciq.ciqcountrygeo')
    ind = try_sql('ciq.ciqsimpleindustry', 'select * from ciq.ciqsimpleindustry')
    cna = try_sql('comp.company', 'select gvkey, conm, loc, fic, sic, gsector from comp.company')
    cgl = try_sql('comp.g_company', 'select gvkey, conm, loc, fic, sic, gsector from comp.g_company')

    name_cols = ['companyid'] + (['companyname'] if 'companyname' in transcripts else [])
    info = (transcripts.sort_values('mostimportantdateutc')[name_cols + ['mostimportantdateutc']]
            .groupby('companyid').agg(**({'companyname': ('companyname', 'last')} if 'companyname' in transcripts else {}),
                                      first_call=('mostimportantdateutc', 'min'), last_call=('mostimportantdateutc', 'max'),
                                      n_calls=('mostimportantdateutc', 'size'))
            .reset_index())
    if cq is not None:
        cols = [c for c in ['companyid', 'countryid', 'simpleindustryid', 'companytypeid', 'companystatustypeid', 'yearfounded']
                if c in cq]
        info = info.merge(cq[cols].drop_duplicates('companyid'), on='companyid', how='left')
        if geo is not None and 'countryid' in info and 'countryid' in geo:
            info = info.merge(geo[[c for c in ['countryid', 'country', 'isocountry2', 'region'] if c in geo]]
                              .drop_duplicates('countryid'), on='countryid', how='left')
        if ind is not None and 'simpleindustryid' in info and 'simpleindustryid' in ind:
            desc = [c for c in ind.columns if 'description' in c.lower()][:1]
            if desc:
                info = info.merge(ind[['simpleindustryid'] + desc].drop_duplicates('simpleindustryid')
                                  .rename(columns={desc[0]: 'industry'}), on='simpleindustryid', how='left')
    last_gv = (transcripts.dropna(subset=['gvkey']).sort_values('mostimportantdateutc')
               .drop_duplicates('companyid', keep='last')[['companyid', 'gvkey']])
    info = info.merge(last_gv, on='companyid', how='left')
    comp = pd.concat([d.assign(comp_file=f) for d, f in [(cna, 'na'), (cgl, 'global')] if d is not None], ignore_index=True)
    if len(comp):
        info = info.merge(comp.drop_duplicates('gvkey'), on='gvkey', how='left')
    us = pd.Series(np.nan, index=info.index, dtype=object)
    if 'country' in info:
        us = info['country'].map(lambda c: np.nan if pd.isna(c) else c == 'United States')
    if 'loc' in info:
        us = us.where(us.notna(), info['loc'].map(lambda c: np.nan if pd.isna(c) else c == 'USA'))
    if us.notna().sum() == 0:
        log('  WARNING: no country information; treating firms with a Compustat North America GVKEY (or any GVKEY) as US')
        us = info['comp_file'].eq('na') if 'comp_file' in info else info['gvkey'].notna()
    info['is_us'] = us.fillna(False).astype(bool)
    save(info, INFO_PATH)
    log(f'  {len(info):,} companies; US {info["is_us"].sum():,}; country known for '
        f'{(info["country"].notna() if "country" in info else pd.Series(False)).mean():.1%}; A took {time.time() - t0:.0f} s')

tl = transcripts.merge(info[['companyid', 'is_us']], on='companyid', how='left')
tl['is_us'] = tl['is_us'].fillna(False).astype(bool)
years = sorted(tl['year'].unique())
by_year = tl.groupby('year').agg(calls=('transcriptid', 'size'), us_calls=('is_us', 'sum'))
log('Calls per year (all / US):', ', '.join(f'{y}: {r.calls:,}/{int(r.us_calls):,}' for y, r in by_year.iterrows()))
log(f'Total: {len(tl):,} calls, {tl["companyid"].nunique():,} firms; US {int(tl["is_us"].sum()):,} calls, '
    f'{tl.loc[tl["is_us"], "companyid"].nunique():,} firms')

# ---------------------------------------------------------------- component download
ensure_connection()
comp_cols = set(db.describe_table(LIB, 'ciqtranscriptcomponent')['name'])
person_cols = [c for c in db.describe_table(LIB, 'wrds_transcript_person')['name'] if c not in comp_cols]
log('Person columns:', person_cols)


def download_components(ids):
    id_list = ','.join(str(int(i)) for i in ids)
    person_select = ''.join(f', p.{c}' for c in person_cols)
    return db.raw_sql(f'''
        select c.*{person_select}
        from {LIB}.ciqtranscriptcomponent as c
        left join {LIB}.wrds_transcript_person as p
          on c.transcriptcomponentid = p.transcriptcomponentid
         and p.transcriptid in ({id_list})
        where c.transcriptid in ({id_list})
        order by c.transcriptid, c.componentorder
    ''')


def component_ids_on_disk(year):
    ids = set()
    for f in glob.glob(os.path.join(COMPONENT_DIR, str(year), 'part_*.parquet')):
        ids.update(int(i) for i in pq.read_table(f, columns=['transcriptid']).column('transcriptid').to_pylist())
    return ids


progress = {'done': 0, 'todo': 0, 't0': time.time()}


def download_year(year, ids, tag):
    year_dir = os.path.join(COMPONENT_DIR, str(year))
    os.makedirs(year_dir, exist_ok=True)
    parts = glob.glob(os.path.join(year_dir, 'part_*.parquet'))
    next_k = max([int(os.path.basename(f)[5:9]) for f in parts], default=-1) + 1
    ids = sorted(set(int(i) for i in ids) - component_ids_on_disk(year))
    chunks = [ids[i:i + TRANSCRIPTS_PER_QUERY] for i in range(0, len(ids), TRANSCRIPTS_PER_QUERY)]
    for k, chunk in enumerate(chunks):
        if free_gb() < args.min_free_gb:
            log(f'STOP: only {free_gb():.1f} GB free on disk (limit {args.min_free_gb} GB). Free space and re-run to resume.')
            return False
        t1 = time.time()
        for attempt in range(3):
            try:
                ensure_connection()
                comp = download_components(chunk)
                break
            except Exception as e:
                log(f'  {year} chunk {k + 1}: attempt {attempt + 1} failed ({first_line(e)}); reconnecting')
                time.sleep(20)
                try:
                    db.close()
                except Exception:
                    pass
                connect()
        else:
            raise RuntimeError(f'{year} chunk {k + 1} failed 3 times')
        progress['done'] += len(chunk)
        if comp.empty:
            log(f'[{tag}] {year} chunk {k + 1}/{len(chunks)}: no component text for {len(chunk)} transcripts')
            continue
        out = os.path.join(year_dir, f'part_{next_k:04d}.parquet')
        next_k += 1
        comp.to_parquet(out + '.tmp', index=False, compression='zstd')   # temp file: a disconnect never leaves half a part
        os.replace(out + '.tmp', out)
        el = time.time() - progress['t0']
        rate = progress['done'] / el if el > 0 else 0
        eta = (progress['todo'] - progress['done']) / rate / 60 if rate > 0 else float('nan')
        log(f'[{tag}] {year} chunk {k + 1}/{len(chunks)}: {comp["transcriptid"].nunique():,} transcripts, {len(comp):,} turns, '
            f'{os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t1:.0f} s | {tag} {progress["done"]:,}/{progress["todo"]:,}, '
            f'about {eta:.0f} min left | free {free_gb():.1f} GB')
    return True


# ---------------------------------------------------------------- B. stratified sample + showcase firms
if os.path.exists(SAMPLE_PATH):
    sample = pd.read_parquet(SAMPLE_PATH)
else:
    rng = np.random.default_rng(20261104)
    rows = []
    for year, g in tl.groupby('year'):
        for is_us, n in [(True, args.sample_us), (False, args.sample_other)]:
            pool = g.loc[g['is_us'] == is_us, 'transcriptid'].astype('int64').to_numpy()
            pick = rng.choice(pool, size=min(n, len(pool)), replace=False) if len(pool) else []
            rows += [(int(i), int(year), is_us, 'random') for i in pick]
    sample = pd.DataFrame(rows, columns=['transcriptid', 'year', 'is_us', 'why'])
    if 'companyname' in tl:
        nm = tl.loc[tl['is_us'], ['companyid', 'companyname']].dropna().drop_duplicates()
        nm['lname'] = nm['companyname'].str.lower().str.strip()
        show = []
        for label, pat in SHOWCASE.items():
            cids = set(nm.loc[nm['lname'].str.contains(pat, regex=True), 'companyid'])
            show.append(tl[tl['companyid'].isin(cids)].assign(showcase=label))
        show = pd.concat(show, ignore_index=True)
        log(f'Showcase firms: {show["showcase"].nunique()} of {len(SHOWCASE)} matched, {len(show):,} calls '
            f'({", ".join(f"{k} {v}" for k, v in show["showcase"].value_counts().items())})')
        show = show[['transcriptid', 'year', 'is_us', 'showcase']].rename(columns={'showcase': 'why'})
        show['transcriptid'] = show['transcriptid'].astype('int64')
        sample = pd.concat([sample, show], ignore_index=True)
    save(sample, SAMPLE_PATH)
log(f'B. Sample: {sample["transcriptid"].nunique():,} calls '
    f'({(sample["why"] == "random").sum():,} random, {(sample["why"] != "random").sum():,} showcase)')
progress.update(done=0, todo=sample['transcriptid'].nunique(), t0=time.time())
for year in sorted(sample['year'].unique(), reverse=True):
    if not download_year(year, sample.loc[sample['year'] == year, 'transcriptid'], 'sample'):
        sys.exit(1)
log(f'B. Sample done in {(time.time() - progress["t0"]) / 60:.1f} min.')

# ---------------------------------------------------------------- size estimate from the random sample
if not os.path.exists(SIZE_PATH):
    rnd = sample[sample['why'] == 'random'][['transcriptid', 'year', 'is_us']].drop_duplicates('transcriptid')
    raw, comp_bytes = {}, 0.0
    for year in rnd['year'].unique():
        want = np.array(sorted(set(rnd.loc[rnd['year'] == year, 'transcriptid'])))
        for f in glob.glob(os.path.join(COMPONENT_DIR, str(year), 'part_*.parquet')):
            if not np.isin(pq.read_table(f, columns=['transcriptid']).column('transcriptid').to_numpy(), want).any():
                continue   # only the sample parts are read in full
            t = pq.read_table(f, columns=['transcriptid', 'componenttext'])
            tid = t.column('transcriptid').to_numpy()
            n = pc.fill_null(pc.binary_length(t.column('componenttext')), 0).to_numpy()
            s = pd.Series(n).groupby(tid).sum()
            mine = s[s.index.isin(want)]
            raw.update({int(k): int(v) for k, v in mine.items()})
            comp_bytes += os.path.getsize(f) * (mine.sum() / max(s.sum(), 1))
    rnd['raw_bytes'] = rnd['transcriptid'].map(raw)
    ratio = comp_bytes / max(rnd['raw_bytes'].sum(), 1)
    mean_b = rnd.dropna(subset=['raw_bytes']).groupby(['year', 'is_us'])['raw_bytes'].mean()
    cnt = tl.groupby(['year', 'is_us']).size()
    est = pd.DataFrame({'calls': cnt, 'mean_raw_bytes': mean_b}).fillna({'mean_raw_bytes': mean_b.mean()})
    est['raw_gb'] = est['calls'] * est['mean_raw_bytes'] / 1e9
    est['zstd_ratio'] = ratio
    est.reset_index().to_csv(SIZE_PATH, index=False)
est = pd.read_csv(SIZE_PATH)
ratio = est['zstd_ratio'].iloc[0]
all_gb, us_gb = est['raw_gb'].sum(), est.loc[est['is_us'].astype(bool), 'raw_gb'].sum()
log(f'SIZE. Raw text (UTF-8): all calls {all_gb:.1f} GB, US {us_gb:.1f} GB. zstd component files are {ratio:.2f} of raw, so '
    f'raw/ciq_components needs about {all_gb * ratio:.1f} GB (all) or {us_gb * ratio:.1f} GB (US). --build-fulltext adds '
    f'the text twice more (about {2 * ratio:.1f}x raw with zstd). Free disk now {free_gb():.1f} GB.')

# ---------------------------------------------------------------- C. full text for the chosen scope
if args.scope != 'none':
    scope = tl if args.scope == 'all' else tl[tl['is_us']]
    if args.extra_companies:
        extra = {int(x) for x in open(args.extra_companies).read().split()}
        scope = pd.concat([scope, tl[pd.to_numeric(tl['companyid'], errors='coerce').isin(extra)]]).drop_duplicates('transcriptid')
        log(f'C. Scope extended by {len(extra)} companies from {args.extra_companies}.')
    todo = {y: set(scope.loc[scope['year'] == y, 'transcriptid'].astype('int64')) - component_ids_on_disk(y) for y in years}
    progress.update(done=0, todo=sum(len(v) for v in todo.values()), t0=time.time())
    log(f'C. Full download, scope {args.scope}: {progress["todo"]:,} calls to go, newest year first.')
    for year in sorted(years, reverse=True):
        if todo[year] and not download_year(year, todo[year], 'full'):
            sys.exit(1)
    on_disk = set().union(*[component_ids_on_disk(y) for y in years])
    log(f'C. Done: {len(on_disk):,} transcripts on disk; {len(set(scope["transcriptid"].astype("int64")) - on_disk):,} '
        f'in scope have no component text.')

# ---------------------------------------------------------------- D. full text per call (optional)
if args.build_fulltext:
    meta_cols = [c for c in ['transcriptid', 'keydevid', 'companyid', 'gvkey', 'companyname', 'headline',
                             'mostimportantdateutc', 'year', 'transcriptcollectiontypename'] if c in transcripts]
    comp_read_cols = ['transcriptid', 'componentorder', 'componenttext', 'transcriptcomponenttypename']

    def part_text(comp):
        comp = comp.sort_values(['transcriptid', 'componentorder'])
        is_qa = comp['transcriptcomponenttypename'].str.contains('Question|Answer', na=False)
        comp['section'] = np.where(is_qa, 'qa', 'presentation')
        full = comp.groupby('transcriptid')['componenttext'].agg('\n'.join).rename('fulltext')
        by_section = comp.groupby(['transcriptid', 'section'])['componenttext'].agg('\n'.join).unstack()
        by_section = by_section.reindex(columns=['presentation', 'qa']).astype(object)
        text = pd.concat([full, by_section], axis=1).reset_index()
        text['n_components'] = text['transcriptid'].map(comp.groupby('transcriptid').size())
        return text

    for year in years:
        year_meta = transcripts.loc[transcripts['year'] == year, meta_cols]
        want = set(year_meta['transcriptid'].astype('int64')) & component_ids_on_disk(year)
        if not want:
            continue
        out = os.path.join(FULLTEXT_DIR, f'fulltext_{year}.parquet')
        template = year_meta.head(0).assign(**{c: pd.Series(dtype='string') for c in ['fulltext', 'presentation', 'qa']},
                                            n_components=pd.Series(dtype='int64'))
        schema = pa.Schema.from_pandas(template, preserve_index=False)
        seen, n_rows = set(), 0
        with pq.ParquetWriter(out + '.tmp', schema, compression='zstd') as writer:
            for f in sorted(glob.glob(os.path.join(COMPONENT_DIR, str(year), 'part_*.parquet'))):
                comp = pd.read_parquet(f, columns=comp_read_cols)
                comp = comp[comp['transcriptid'].isin(year_meta['transcriptid']) & comp['componenttext'].notna()]
                if comp.empty:
                    continue
                text = part_text(comp)
                assert seen.isdisjoint(text['transcriptid']), f'{f} repeats transcripts from an earlier part'
                seen.update(text['transcriptid'])
                ft = year_meta.merge(text, on='transcriptid', how='inner')
                writer.write_table(pa.Table.from_pandas(ft, schema=schema, preserve_index=False))
                n_rows += len(ft)
        os.replace(out + '.tmp', out)
        log(f'D. fulltext_{year}: {n_rows:,} rows')

try:
    db.close()
except Exception:
    pass
log(f'Finished. Free disk {free_gb():.1f} GB.')
