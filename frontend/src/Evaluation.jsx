import React from 'react';
import {useResource} from './api';
import {Resource} from './Workspace';

const names={'vgg-search-v1':'VGG16','forest-v1':'HOG + Random Forest','cnn-continued-v1':'Custom CNN'};
const metrics={accuracy:'Accuracy',precision:'Precision',recall:'Sensitivity',specificity:'Specificity',f1:'F1',roc_auc:'ROC-AUC',average_precision:'Average precision'};
const value=(key,v)=>['accuracy','precision','recall','specificity'].includes(key)?(v*100).toFixed(1)+'%':v.toFixed(3);

export function Evaluation({compare}) {
  const state=useResource('metrics');
  return <Resource state={state}>{({internal})=>{
    const primary=internal.models[internal.primary];
    const m=primary.calibrated;
    return <><div className="panel"><h2>{compare?'Held-out model comparison':'Frozen VGG16 operating point'}</h2>
    <p>{primary.images} exams · {primary.patients} patients · Independent internal test</p>
    <div className="table-responsive"><table className="table align-middle"><caption>{compare?'Each model uses its own calibration-selected threshold.':'95% intervals resample patients to account for repeated exams.'}</caption>
    <thead><tr><th>Metric</th>{compare?Object.keys(internal.models).map(k=><th key={k}>{names[k] || k}</th>):<><th>Estimate</th><th>95% interval</th></>}</tr></thead>
    <tbody>{Object.entries(metrics).map(([k,label])=><tr key={k}><th scope="row">{label}</th>{compare?
      Object.values(internal.models).map((model,i)=><td key={i}>{value(k,model.calibrated[k])}</td>):
      <><td>{value(k,m[k])}</td><td>{value(k,primary.confidence_intervals_95[k].lower)} – {value(k,primary.confidence_intervals_95[k].upper)}</td></>}</tr>)}</tbody></table></div></div>
    <section className="panel"><h2>{compare?'Model selection':'Classification errors'}</h2><p>{compare?'VGG16 was selected using validation performance before the test outcomes were examined. External validation is pending.':
      'The model flagged '+m.tp+' of '+(m.tp+m.fn)+' annotated opacities. It also flagged '+m.fp+' of '+(m.fp+m.tn)+' reference-negative exams. Only sensitivity reached its research target.'}</p></section></>;
  }}</Resource>;
}
