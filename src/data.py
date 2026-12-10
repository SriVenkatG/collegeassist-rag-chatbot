import io
import hashlib
import pandas as pd


def load_dataset(raw: bytes, filename: str):
    if len(raw) > 5_000_000:
        raise ValueError('Dataset exceeds 5 MB.')
    if filename.lower().endswith('.csv'):
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
    elif filename.lower().endswith('.json'):
        df = pd.read_json(io.BytesIO(raw), dtype=False)
    else:
        raise ValueError('Use CSV or JSON.')
    if not {'question', 'answer'} <= set(df.columns):
        raise ValueError('Required columns: question, answer.')
    df = df.fillna('').astype(str).apply(lambda col: col.str.strip())
    original = len(df)
    invalid = df[(df.question == '') | (df.answer == '')]
    df = df.drop(invalid.index)
    duplicates = df[df.assign(q=df.question.str.casefold(), a=df.answer.str.casefold()).duplicated(['q','a'])]
    df = df.drop(duplicates.index).reset_index(drop=True)
    if df.empty:
        raise ValueError('No valid records.')
    for col, default in [('category','General'),('source',filename)]:
        if col not in df: df[col] = default
    df['id'] = [f'FAQ-{i+1:03d}' for i in range(len(df))] if 'id' not in df or df.id.duplicated().any() or (df.id=='').any() else df.id
    conflicts = df[df.question.str.casefold().duplicated(keep=False)]
    stats = dict(original=original, cleaned=len(df), missing=len(invalid), duplicates=len(duplicates), conflicts=len(conflicts), fingerprint=hashlib.sha256(raw).hexdigest())
    return df, stats, pd.concat([invalid,duplicates]), conflicts


def documents(df):
    result=[]
    for row in df.to_dict('records'):
        words=row['answer'].split()
        for start in range(0,len(words),180):
            excerpt=' '.join(words[max(0,start-20):start+180])
            result.append({**row,'chunk':excerpt,'text':f"{row['category']} | {row['question']} | {excerpt}"})
    return result
