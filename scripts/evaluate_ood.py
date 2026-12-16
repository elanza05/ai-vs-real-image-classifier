"""Compare unseen generators using the same real controls for each generator."""
import argparse, io, zipfile, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from sklearn import metrics
from check_outputs import index, baseline, RUNS, MODELS

def dataset(root):
    df = pd.read_csv(root/'metadata.csv',dtype=str,keep_default_na=False)
    seen = set()
    for row in df.itertuples():
        p = (root/row.filepath).resolve()
        if root.resolve() not in p.parents or p.suffix.lower() not in ('.jpg','.jpeg','.png'):
            raise ValueError(row.filepath)
        if row.category not in ('animals','city','food','nature','people'):
            raise ValueError(row.category)
        if row.label not in ('real','ai_generated') or (row.generator=='real')!=(row.label=='real') or row.generator.lower() in ('combined','','sdxl'):
            raise ValueError(row.generator)
        with Image.open(p) as im:
            digest = hashlib.sha256(im.convert('RGB').tobytes()).digest()
        if digest in seen:
            raise ValueError('Duplicate image: '+row.filepath)
        seen.add(digest)
    if df.label.nunique()!=2:
        raise ValueError('Include real and generated images')
    return df.rename(columns={'label':'true_label','generator':'generator_name'})

def summarize(df):
    y = (df.true_label=='ai_generated').astype(int)
    pred = (df.pred_label=='ai_generated').astype(int)
    tn,fp,fn,tp = metrics.confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision,recall,f1,_ = metrics.precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(n_samples=len(y),n_real=tn+fp,n_ai=tp+fn,loss=df.nll.mean(),
                accuracy=metrics.accuracy_score(y,pred),macro_f1=metrics.f1_score(y,pred,average='macro'),
                ai_f1=f1,ai_precision=precision,ai_recall=recall,roc_auc=metrics.roc_auc_score(y,df.prob_ai),
                tp=tp,tn=tn,fp=fp,fn=fn)

def predict(df, root, z, info, model_name):
    import torch
    from models.classifier import build_classifier
    from src.dataset import get_transforms, LABEL_TO_IDX
    model = build_classifier(model_name=model_name,pretrained=False)
    model.load_state_dict(torch.load(io.BytesIO(z.read(info)),map_location='cpu',weights_only=True))
    model.eval()
    tf = get_transforms(224)[1]
    logits = []
    with torch.inference_mode():
        for start in range(0,len(df),16):
            images = []
            for path in df.filepath.iloc[start:start+16]:
                with Image.open(root/path) as im:
                    images.append(tf(im.convert('RGB')))
            logits.append(model(torch.stack(images)))
        scores = torch.cat(logits)
        labels = torch.tensor(df.true_label.map(LABEL_TO_IDX).tolist())
        result = df.copy()
        result[['prob_real','prob_ai']] = scores.softmax(1).numpy()
        result['pred_label'] = np.where(scores.argmax(1).numpy(),'ai_generated','real')
        result['nll'] = torch.nn.functional.cross_entropy(scores,labels,reduction='none').numpy()
    return result

def plots(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for weight in ('unweighted','weighted'):
        sub = data[(data.stage=='frozen10_ft5') & (data.class_weights==weight)]
        suffix = '' if weight=='unweighted' else '_weighted'
        fig,axes = plt.subplots(2,1,figsize=(10,8),layout='constrained')
        for ax,key,title in zip(axes,['accuracy','ai_recall'],['Accuracy','AI recall']):
            table = sub.pivot(index='model',columns='generator_name',values=key).reindex(MODELS)
            table.insert(0,'SDXL test',sub.groupby('model')['baseline_'+key].first())
            (100*table).plot.bar(ax=ax,rot=0,ylim=(0,105),ylabel='Percent',xlabel='',title=title)
            ax.legend(loc='upper left',bbox_to_anchor=(1,1))
        fig.suptitle('Fine-tuned models • '+weight)
        fig.savefig(out/f'cross_generator_comparison{suffix}.png',dpi=160)
        plt.close(fig)
        fig,axes = plt.subplots(2,2,figsize=(8,7),layout='constrained')
        for ax,m in zip(axes.flat,MODELS):
            r = sub[(sub.model==m)&(sub.generator_name=='combined')].iloc[0]
            metrics.ConfusionMatrixDisplay(np.array([[r.tn,r.fp],[r.fn,r.tp]]),display_labels=['Real','AI']).plot(ax=ax,cmap='Blues',colorbar=False)
            ax.set_title(m)
        fig.suptitle('Combined unseen generators • fine-tuned • '+weight)
        fig.savefig(out/f'ood_confusion_matrices{suffix}.png',dpi=160)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--ood',type=Path,default=Path('../dataset/ood'))
    parser.add_argument('--out',type=Path,default=Path('outputs/ood_results'))
    args = parser.parse_args()
    df = dataset(args.ood)
    generators = sorted(set(df.generator_name)-{'real'})
    logs, rows = [], []
    with zipfile.ZipFile(args.archive) as z:
        files = index(z)
        for name,tags in RUNS.items():
            print(name,flush=True)
            base = baseline(z,files,name)
            result = predict(df,args.ood,z,files[name,'best_model.pt'],tags['model'])
            logs.append(result.assign(run_name=name,**tags))
            for g in generators+['combined']:
                part = result if g=='combined' else result[result.generator_name.isin(['real',g])]
                rows.append(dict(run_name=name,**tags,generator_name=g,**summarize(part),
                                 baseline_accuracy=base['accuracy'],baseline_ai_recall=base['ai_recall']))
    args.out.mkdir(parents=True,exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.out/'ood_summary_metrics.csv',index=False)
    pd.concat(logs).to_csv(args.out/'ood_per_image_predictions.csv',index=False)
    plots(data,args.out)
    with zipfile.ZipFile(args.out.parent/'ood_results.zip','w',zipfile.ZIP_DEFLATED) as bundle:
        for p in args.out.iterdir():
            if p.suffix in ('.png','.csv'):
                bundle.write(p,'ood_results/'+p.name)

if __name__=='__main__':
    main()
