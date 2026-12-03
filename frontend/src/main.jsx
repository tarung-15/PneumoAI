import React, {useEffect, useState} from 'react';
import {createRoot} from 'react-dom/client';
import 'bootstrap/dist/css/bootstrap.min.css';
import './style.css';
import {Workspace} from './Workspace';
import {Evaluation} from './Evaluation';

const pages = {
  home:['Overview','Pediatric chest X-ray research'],
  prediction:['Prediction dashboard','Analyze an approved radiograph'],
  gallery:['Sample gallery','Approved research samples'],
  performance:['Performance','Model performance'],
  comparison:['Model comparison','Compare classifiers'],
  methodology:['Dataset & methodology','Dataset and methodology'],
  about:['About','About PneumoAI'],
  limitations:['Limitations','Limitations and medical disclaimer']
};
const repo='https://github.com/tarung-15/PneumoAI';
function Home() {
  const cells=[[74,'Detected opacity','tp'],[3,'Missed opacity','fn'],[47,'Correct negative','tn'],[132,'False alarm','fp']];
  return <><section className="hero"><div><div className="overline">VGG16 · Internal evaluation</div>
  <h2>What did the model detect?</h2><p>On 256 held-out radiographs, VGG16 detected 74 of 77 annotated opacities. It also raised 132 false alarms.</p>
  <a href="#performance" className="hero-link">Read the evaluation <span aria-hidden="true">↗</span></a></div>
  <figure><div className="waffle" aria-hidden="true">{cells.flatMap(([n,,cls])=>Array.from({length:n},(_,i)=><i key={cls+i} className={cls}/>))}</div><figcaption>One square per held-out exam</figcaption></figure></section>
  <div className="legend">{cells.map(([n,label,cls])=><span key={cls}><i className={cls}/>{label} <b>{n}</b></span>)}</div>
  <h2 className="section-heading">Explore the workspace</h2>
  <div className="tiles">{[['prediction','Prediction dashboard','Review a sample, its opacity score and its Grad-CAM overlay.'],['comparison','Compare models','Compare the forest, custom CNN and VGG16 on the same patients.'],['methodology','Study design','Follow patient linkage, preprocessing and independent evaluation.']].map(([key,title,copy])=><a className="tile" key={key} href={'#'+key}><h3>{title} <span aria-hidden="true">↗</span></h3><p>{copy}</p></a>)}</div></>;
}
function Article({page}) {
  if (page==='methodology') return <section className="panel"><h2>One patient, one partition</h2><p>The RSNA pediatric cohort contains 1,276 frontal exams from 561 patients under 18. Original NIH patient identifiers link repeated exams before splitting.</p><table className="table"><thead><tr><th>Partition</th><th>Exams</th><th>Patients</th></tr></thead><tbody>{[['Training',767,335],['Validation',125,59],['Calibration',128,54],['Test',256,113]].map(([k,n,p])=><tr key={k}><th>{k}</th><td>{n}</td><td>{p}</td></tr>)}</tbody></table><p>Images retain their aspect ratio when resized to 224 × 224. VGG16 receives three grayscale channels and applies ImageNet preprocessing. Augmentation experiments used training images only.</p><a href={repo+'/blob/main/DATASET_CARD.md'}>Read the dataset card ↗</a></section>;
  if (page==='about') return <section className="panel"><h2>A reproducible imaging study</h2><p>PneumoAI investigates how well image classifiers recognize the RSNA lung-opacity annotation on pediatric chest radiographs. The comparison includes a HOG-based Random Forest, a custom convolutional network and an ImageNet-pretrained VGG16.</p><p>The Django API serves the frozen model and computes class-specific Grad-CAM. The React workspace presents the measured outcomes and their limitations.</p><a href={repo}>Explore the project repository ↗</a></section>;
  return <section className="panel"><h2>Educational research use only</h2><p>Clinical diagnosis, treatment and individual health decisions are outside the scope of PneumoAI. The opacity score measures a model response to an image annotation. It cannot establish the cause of an opacity.</p><h3>False positives and missed findings</h3><p>The model missed three annotated opacities in the independent internal test and flagged 132 reference-negative exams. A bright Grad-CAM region cannot establish medical correctness.</p><h3>Population and input limits</h3><p>The pediatric cohort comes from a single source. Performance in adults, other hospitals and different acquisition settings is unknown. Blank and noise images also crossed the operating threshold. Only approved, de-identified research samples are eligible.</p><a href={repo+'/blob/main/MODEL_CARD.md'}>Read the model card ↗</a></section>;
}
function App() {
  const [hash,setHash]=useState(location.hash);
  const [open,setOpen]=useState(false);
  useEffect(()=>{const update=()=>{setHash(location.hash);setOpen(false);window.scrollTo(0,0);document.getElementById('main')?.focus();};window.addEventListener('hashchange',update);return ()=>window.removeEventListener('hashchange',update);},[]);
  const [page='home',sample]=hash.slice(1).split('/').filter(Boolean);
  const title=pages[page]?.[1] || 'Page unavailable';
  useEffect(()=>{document.title=title+' · PneumoAI';},[title]);
  return <><a className="skip" href="#main" onClick={e=>{e.preventDefault();document.querySelector('main').focus();}}>Skip to content</a>
  <aside><div className="brand-row"><a className="brand" href="#home"><span aria-hidden="true">✚</span> PneumoAI</a><button className="menu" aria-expanded={open} aria-controls="navigation" onClick={()=>setOpen(!open)}>Menu</button></div>
  <nav id="navigation" aria-label="Research workspace" className={open?'open':''}>{Object.entries(pages).map(([id,[name]])=><a key={id} href={'#'+id} aria-current={page===id?'page':undefined}>{name}</a>)}</nav><div className="side-foot">Pediatric imaging research</div></aside>
  <main id="main" tabIndex="-1"><header><div className="overline">PneumoAI / Research workspace</div><h1>{title}</h1></header>
  {page==='home'?<Home/>:['gallery','prediction'].includes(page)?<Workspace key={hash} gallery={page==='gallery'} initial={sample}/>:['performance','comparison'].includes(page)?<Evaluation compare={page==='comparison'}/>:pages[page]?<Article page={page}/>:<a href="#home">Return to overview</a>}
  <footer>Educational research prototype <span>·</span> <a href="#limitations">Medical disclaimer</a></footer></main></>;
}
createRoot(document.getElementById('root')).render(<App/>);
