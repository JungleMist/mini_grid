"""Build the course report and presentation content from frozen local evidence."""
import json, argparse
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import csv
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'results/analysis/course_delivery_20261104_evidence_v2'
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
 d=Document();sec=d.sections[0];sec.page_height=Inches(11.69);sec.page_width=Inches(8.27);sec.top_margin=sec.bottom_margin=Inches(.7);sec.left_margin=sec.right_margin=Inches(.75)
 for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
  st=d.styles[name];st.font.name='Arial';st.font.color.rgb=RGBColor(0,0,0)
 d.styles['Normal'].font.size=Pt(10.5);d.styles['Normal'].paragraph_format.space_after=Pt(7)
 d.styles['Normal'].paragraph_format.line_spacing=1.10
 d.styles['Title'].font.size=Pt(25);d.styles['Heading 1'].font.size=Pt(17);d.styles['Heading 2'].font.size=Pt(12)
 def para(t):d.add_paragraph(t)
 def h(t):d.add_heading(t,1)
 def page():d.add_page_break()
 def fig(name,width,caption):d.add_picture(str(E/(name+'.png')),width=Inches(width));d.add_paragraph(caption,'Caption')
 def table(rows,widths=None):
  t=d.add_table(rows=0,cols=len(rows[0]));t.autofit=False
  for i,row in enumerate(rows):
   cells=t.add_row().cells
   for j,v in enumerate(row):
    cells[j].text=str(v)
    if widths:cells[j].width=Inches(widths[j])
    cells[j].vertical_alignment=1
    pr=cells[j]._tc.get_or_add_tcPr();b=OxmlElement('w:tcBorders')
    for edge in ['top','left','bottom','right']:
     el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');b.append(el)
    pr.append(b);shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DCE7ED' if i==0 else ('F4F6F7' if i%2==0 else 'FFFFFF'));pr.append(shade)
    for par in cells[j].paragraphs:
     par.paragraph_format.space_before=Pt(5);par.paragraph_format.space_after=Pt(5)
     for r in par.runs:r.font.size=Pt(9);r.bold=i==0
  return t
 d.add_heading('Memory and Stability in Sparse Reward Navigation',0)
 para('AIAA4220 Final Simulation Project   •   Track 1 MiniGrid   •   4 November 2026')
 h('Abstract')
 para('We compare single-frame PPO with four-frame PPO on partially observed MiniGrid DoorKey. Each policy trains for 1,000,000 environment steps on 6×6 and receives final evaluation on 100 fixed episodes each on 6×6 and 8×8. The initial three-seed comparison suggests gains, but the ten-seed extension gives 81.1% versus 87.2% success on 6×6 and 46.5% versus 44.7% on 8×8. Paired intervals span zero. Four-frame PPO also has lower mean validation AUC. A supplementary CNN–LSTM policy reaches 57.7% and 39.9%, with four of ten seeds failing all deterministic validation evaluations. These observations support a budget-specific conclusion: extra temporal context does not establish a stable learning or transfer advantage under this configuration. Seed variation, optimization, and task stages matter when interpreting memory interventions.')
 h('1 Research question and hypothesis')
 para('DoorKey combines key search, pickup, unlocking, and goal navigation under sparse reward. The agent receives a local 7×7 symbolic image rather than a full map. A single observation may omit previously seen objects or locations. Our primary hypothesis is that a short observation history can improve final 6×6 success by reducing this ambiguity. Required 8×8 zero-shot evaluation tests whether the same intervention transfers beyond the training size [1,2].')
 para('The primary controlled modification is K=4 frame stacking against K=1 PPO. CNN–LSTM is a supplementary method variant, not a capacity-controlled test of memory. We retain every training seed and the policy at the fixed budget endpoint. Neither the course requirement nor our analysis requires a positive result.')
 h('Scope of the evidence')
 para('The course specifies three seeds. We retain that original cohort and report a ten-seed extension to assess repeatability. The ten-seed K=1/K=4 estimates come from the archived paired analysis. Local raw records and final weights currently support a renewed audit of original seeds 0–2. All ten LSTM raw records and final weights are available locally. Section 6 distinguishes these evidence levels.')
 page();h('2 Baseline and bounded modification')
 para('We adapt the official MiniGrid Stable-Baselines3 tutorial feature extractor to DoorKey [3]. ImgObsWrapper retains only the partial image. VecTransposeImage gives a channel-first 3×7×7 tensor. The three stride-one 2×2 convolutions have 16, 32, and 64 channels with ReLU activations. Flattening feeds a 128-dimensional ReLU feature layer and separate two-layer 64-unit Tanh policy/value heads. Symbolic object, color, and state values enter without RGB conversion or division by 255.')
 table([['Setting','K=1 baseline','K=4 modification'],['Observation','3×7×7 current image','12×7×7 ordered history'],['CNN feature dimension','128','128'],['Policy parameters','167,096','167,672'],['Memory on reset','Current image only','Zero-padded history'],['Reward and other inputs','Native reward, image only','Identical']],[2.2,2.25,2.25])
 para('K=4 stacks frames from oldest to newest along channels. Reset clears history, including automatic episode resets. The first convolution adds 576 parameters, approximately 0.345% of the complete K=1 policy. This small increase does not establish equal compute cost or isolate temporal content from initialization and capacity effects. We do not add direction, mission text, full maps, action masks, or privileged state to the policy.')
 h('PPO configuration and tutorial deviations')
 para('Both methods use learning rate 3×10⁻⁴, rollout length 2,000, minibatch size 100, 10 update epochs, γ=0.99, GAE λ=0.95, clipping 0.2, advantage normalization, entropy coefficient 0, value coefficient 0.5, and gradient clipping 0.5. We use no target KL, value clipping, SDE, reward shaping, or reward normalization. The rollout/minibatch sizes differ from SB3 defaults 2,048/64 so 50k validation segments and the 1M budget are exactly divisible [4]. This is a declared project adaptation, applied to both arms.')
 h('Supplementary recurrent policy')
 para('RecurrentPPO uses the same single-frame CNN features and separate one-layer 128-dimensional actor and critic LSTMs [5]. The complete policy has 431,288 parameters. Hidden states reset at episode start and persist only within the evaluated episode. Scalar PPO hyperparameters match, but sequence padding, optimization, capacity, and initialization differ. Therefore an LSTM comparison tests this complete method under a fixed budget, rather than memory alone.')
 page();h('3 Controlled protocol and reproducibility')
 table([['Protocol item','Frozen choice'],['Training','6×6 only, 1M environment steps per seed'],['Training seeds','Original 0–2; extension 3–9; retain all'],['Validation','Every 50k, 100 episodes, seeds 10000–10099'],['Final test','final.zip, 100 episodes per size, seeds 20000–20099'],['Transfer','8×8, no training or parameter adaptation'],['Action rule','Deterministic prediction in every evaluation'],['Primary outcome','6×6 episode success, with 8×8 reported separately']],[1.65,5.05])
 para('Training and evaluation use separate environments and preserve training RNG state around validation. The native horizons remain 360 steps for 6×6 and 640 for 8×8. Success requires goal termination and positive native reward. Failure contributes zero return. Native successful reward decreases with episode length. Consequently success, return, and successful path length are related, and raw returns across sizes do not isolate route efficiency [2].')
 para('Software records identify Python 3.11, MiniGrid 3.1.0, Gymnasium 1.2.0, SB3 2.7.0, PyTorch 2.7.1, and SB3-Contrib 2.7.0 for recurrence. Reported runs use Linux x86_64 and CPU with one PyTorch thread. Records list an available RTX 3090, but training device is CPU. Runtime metadata do not identify a reliable CPU model, and shared-machine load is uncontrolled. Timing is operational wall time, not an isolated architecture benchmark.')
 h('Uncertainty and metric definitions')
 para('We report mean ± sample SD across training seeds. Paired bootstrap intervals resample the ten training-seed differences, not the 1,000 model–episode outcomes. Small samples, two-point-like failure distributions, and multiple exploratory metrics limit inference. AUC integrates validation success from 50k to 1M and divides by 950k. We infer no value at step zero. Steps to 80% means first scheduled crossing, not sustained success. Unreached thresholds and successful-step medians for zero-success policies remain undefined.')
 para('Different environment seed numbers do not guarantee unique layouts. The fixed test list has already informed diagnosis and the recurrent follow-up. We therefore describe it as the original evaluation protocol rather than a fresh blind test. No reserved new test set is used, and no extra training is performed for this report.')
 page();h('4 Quantitative results')
 table([['Metric','K=1','K=4','CNN–LSTM'],['6×6 success (%)','81.1 ± 31.6','87.2 ± 30.8','57.7 ± 49.8'],['8×8 success (%)','46.5 ± 21.8','44.7 ± 21.2','39.9 ± 37.0'],['6×6 mean return','0.7853','0.8393','0.5573'],['8×8 mean return','0.4539','0.4313','0.3827'],['6×6 success steps¹','12.28 (9/10)','14.22 (9/10)','13.00 (6/10)'],['8×8 success steps¹','16.22 (9/10)','22.94 (9/10)','20.75 (6/10)'],['Normalized AUC','0.7148','0.6103','0.4250'],['First 80%, k steps²','211.1 (9/10)','394.4 (9/10)','350.0 (6/10)'],['Wall time, min/seed','31.2','32.4','113.4']],[2.35,1.45,1.45,1.45])
 d.add_paragraph('Table 1. All ten training seeds. Success uses mean ± SD. ¹Mean of per-seed successful-episode medians, with defined seed count. ²Conditional mean among seeds that reach the threshold; not an all-seed speed estimate. Other cells are seed means. Wall time includes in-training validation and saving, excluding final testing.','Caption')
 fig('learning',6.65,'Figure 1. Validation curves, ten seeds per method. Thin lines show each seed; thick lines show the mean; shading is ± sample SD clipped to [0,1]. K=1/K=4 curves are imported historical records.')
 para('K=4 minus K=1 is +6.1 percentage points on 6×6, with paired 95% bootstrap interval [−22.8, +34.3], and −1.8 points on 8×8, with [−22.8, +18.6]. Both intervals span zero. The mean AUC difference is −0.1046. These estimates support uncertainty about endpoint improvement and no observed mean sample-efficiency or transfer advantage.')
 page();h('5 Success and failure trajectories')
 fig('cases',6.65,'Figure 2. Two successes and two failures from 8×8 final-policy records. For each method, select the first success and first failure by training seed then map seed. K is the initial key, D the initial door, G the goal; circles mark starts and crosses mark final positions. Paths include repeated visits.')
 cases=json.loads((E/'cases.json').read_text())
 for i,r in enumerate(cases):
  events=[(v['step']+1,e) for v in r['trajectory'] for e in v['events']]
  detail=', '.join(f'{e} at {step}' for step,e in events[:5]) or 'no recorded milestone event'
  para(f"Case {chr(65+i)}. {'K=1' if r['experiment']=='baseline' else 'K=4'}, training seed {r['training_seed']}, map {r['episode_seed']}: {'success' if r['success'] else 'failure'} after {r['steps']} steps. Recorded milestones: {detail}. {'The policy completes the key–door–goal chain on this layout.' if r['success'] else 'The episode reaches its time limit without reaching the goal. The path locates the observed failure stage, but does not identify a memory or exploration cause.'}")
 h('Behavioral interpretation')
 para('Success cases show that each feed-forward method can execute the full chain on some transferred layouts. Failure cases reveal where progress stops or repeats. They are illustrative original-cohort trajectories, not a representative estimate over all ten seeds. In the original three-seed 8×8 diagnosis, K=4 has fewer pre-door failures, but many remaining failures occur after opening a door. Opening does not guarantee passing through it or reaching the goal. Repeated position and heading omit observation history and object state, so they cannot alone establish a deterministic policy loop.')
 para('For LSTM, the archived ten-seed analysis records 423 failures on 6×6: 366 before a recorded key pickup and 57 after pickup but before opening. On 8×8, 601 failures include 420 before pickup, 65 before opening, and 116 after opening. These are descriptive stage counts. The different pattern cautions against assigning all methods the same failure mechanism.')
 page();h('6 Stability costs and evidence limits')
 para('The initial three-seed K=1/K=4 result is 95.67% versus 99.33% on 6×6 and 39.67% versus 49.67% on 8×8. Extending to ten seeds reduces the 6×6 means and reverses the sign of the 8×8 difference. Keeping both cohorts makes visible how a favorable small sample can mislead. The extension adds 14M training steps beyond the initial 6M, while preserving the 1M per-policy budget. The LSTM study adds another 10M. Aggregate training cost is therefore 30M steps across methods, excluding validation and final evaluation.')
 para('LSTM seeds 1, 2, 5, and 8 have zero success in all 20 deterministic validation checkpoints and both final tests. Training logs nevertheless contain occasional positive-reward episodes. Thus “never encountered reward” is not an accurate explanation. The current optimization and sparse-reward setting do not consistently turn occasional reward into a reliable policy. The six successful seeds do not replace the full ten-seed denominator.')
 para('LSTM has 2.58 times the K=1 parameters and about 3.73 times its recorded training time, although runtime comparisons are confounded by machine load and execution batch. Poorer aggregate performance cannot establish that recurrent memory is generally harmful. A stronger causal study would require capacity-matched and state-reset controls, and any tuning would need development maps and a newly frozen evaluation protocol.')
 h('Evidence verification')
 para('The local audit revalidates original K=1/K=4 seeds 0–2 and all ten LSTM runs against episode records and metadata. All 16 local final checkpoint files match their recorded final-test hashes and load successfully. A deterministic 16-episode replay covers K=1 seed 0, K=4 seed 0, and LSTM seeds 0 and 1 on both sizes, using maps 20000 and 20001; outcomes, lengths, and returns match recorded results. This is a selective replay check, not a full experiment rerun. The historical baseline training summaries lack a training-time weight hash, which cannot be reconstructed retroactively.')
 para('K=1/K=4 seeds 3–9 currently enter through the archived ten-seed tables and audit rather than a renewed local raw-record audit. Their complete raw directories and weights are needed to strengthen that evidence chain. Archived code snapshots also differ across historical batches; the report preserves this limitation rather than claiming byte-identical source versions. The local engineering suite passes 52 tests; that result checks implementation behavior and does not establish learning performance.')
 h('7 Conclusion')
 para('Under the fixed budget, frame stacking yields an uncertain mean 6×6 endpoint gain, with lower mean validation AUC and no mean 8×8 gain. The recurrent variant shows larger training instability and cost. The defensible contribution is a controlled, reproducible comparison that exposes seed sensitivity and task-stage failures. These results do not settle the general value of memory in navigation.')
 page();h('References')
 refs=['[1] AIAA4220. Final Simulation Project Handbook, Fall 2026, Sections 2, 3.1 and 4–7. Supplied course document.','[2] Farama Foundation. MiniGrid DoorKey environment. https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/','[3] Farama Foundation. Training with Stable Baselines3. https://minigrid.farama.org/content/training/','[4] Stable-Baselines3. PPO documentation, version 2.7.0. https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html','[5] SB3-Contrib. Recurrent PPO documentation, version 2.7.0. https://sb3-contrib.readthedocs.io/en/v2.7.0/modules/ppo_recurrent.html','[6] Project experiment records. results/analysis/paired_extension_20261101/comparison_cumulative10 and results/analysis/course_delivery_20261104_lstm. Archived metrics, source/runtime snapshots, and per-episode records.','[7] Project course evidence. results/analysis/course_delivery_20261104_evidence_v2. Local inventory, selective replay, plotting inputs, and case identities.']
 for t in refs:para(t)
 page();h('Contribution and AI use disclosure')
 para('Generative AI assistance: OpenAI Codex assisted with implementation, debugging, tests, result auditing, analysis scripts, report drafting, slide preparation, and document layout. Numerical statements derive from the stored experiment records. Automated checks validate records and selected replay outcomes; team members remain responsible for checking the interpretation, citations, and all submitted content.')
 para('Named individual contributions and authorship must be confirmed by the team before submission. The repository history documents code activity but does not establish each student’s research, writing, or presentation contribution. The accompanying contribution form records the facts required for that confirmation. No individual allocation is asserted here.')
 para('Each member should be able to explain the observation pipeline, PPO budget, frame reset behavior, recurrent state handling, evaluation protocol, uncertainty, failure cases, and the distinction between engineering tests and learning results.')
 # Page numbering.
 footer=sec.footer.paragraphs[0];footer.alignment=2
 fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
 for node in list(d.styles.element.iter(qn('w:pBdr'))): node.getparent().remove(node)
 for node in list(d.element.iter(qn('w:pBdr'))): node.getparent().remove(node)
 d.save(a.output)
 print(a.output)
if __name__=='__main__':main()
