import argparse,pandas as pd
from data.schema import validate_ryu_schema,FEATURES,STAGE_LABELS
p=argparse.ArgumentParser();p.add_argument('--data',required=True);a=p.parse_args();df=pd.read_csv(a.data);validate_ryu_schema(df);print('ROWS',len(df));print('FEATURES',len(FEATURES));print('STAGES',df.stage.value_counts().sort_index().to_dict());print('NODES',df.node_id.value_counts().to_dict());print('OK: exact Ryu LRBH schema')
