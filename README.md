<h1 align="center">Embodied Intelligence in Endovascular Robot Navigation</h1>
<h1 align="center">血管介入手术机器人具身导航 (医疗机器人具身智能)</h1>	

<p align="center"> </p>

# Contents - 目录

<nav>
  <ul>
    <li><a href="#start">1. Medical Background - 血管介入手术医学背景</a></li>
    <li><a href="#info">2. Embodied Intelligence in Medical Robotics - 医疗机器人具身智能</a></li>
    <li><a href="#algorithm">3. Algorithm - 算法理论</a>
    <li><a href="#robotics">4. Endovascular Robotics - 血管介入手术机器人</a>
    <li><a href="#paper_list">5. Paper Lists regarding Endovascular Robot Navigation - 血管介入机器人自主导航论文列表</a></li>
    <li><a href="#medical-imaging">6. Medical Imaging for Endovascular Intervention - 血管介入医学影像</a></li>
    <li><a href="#multimodal-interaction">7. Multimodal Perception and Human–Robot Interaction for Endovascular Intervention - 血管介入多模态感知与人机交互</a></li>
    <li><a href="#Contributors">8. Contributors and Institutes</a></li>
    <li><a href="#cite">👍 Citation - 引用</a></li>
    <li><a href="#license">🏷️ License - 许可证</a></li>
    <li><a href="#star-history">⭐️ Star History - Star历史</a></li>
  </ul>
</nav>

<section id="start"></section>

# 1. Medical Background - 血管介入手术医学背景

Clinical trials and guidelines below establish the clinical indications, patient outcomes and procedural context of conventional endovascular therapy; they do not establish the clinical efficacy of robotic autonomy. Robot-specific clinical evidence is collected in [Section 4](#robotics), and sensor-guided clinical evidence in [Section 7](#multimodal-interaction).

## 1.0 Panvascular Medicine and Polyvascular Disease - 泛血管医学与多血管床疾病

Panvascular medicine treats the vascular system as an interconnected whole, linking diseases across coronary, cerebrovascular, aortic, renal and peripheral vascular territories. Polyvascular disease is a narrower clinical phenotype, typically indicating disease in at least two vascular beds; structural heart procedures via vascular access are included separately for their shared interventional technologies, not classified as atherosclerosis. Foundational reference: Lanzer and Topol (eds.), [Pan Vascular Medicine: Integrated Clinical Management](https://doi.org/10.1007/978-3-642-56225-9) (Springer, 2002). For the complementary device–vessel research framework, see [Section 4.3](#robotics).

* **[JAMA 2010]** Comparative determinants of 4-year cardiovascular event rates in stable outpatients at risk of or with atherothrombosis, [website](https://doi.org/10.1001/jama.2010.1322) (REACH Registry; polyvascular disease associated with higher cardiovascular risk)

* **[NEJM 2017]** Rivaroxaban with or without Aspirin in Stable Cardiovascular Disease, [website](https://doi.org/10.1056/NEJMoa1709118) (COMPASS; RCT, 27,395 participants with stable atherosclerotic vascular disease)

* **[JAMA Netw. Open 2022]** Prevalence and Vascular Distribution of Multiterritorial Atherosclerosis Among Community-Dwelling Adults in Southeast China, [website](https://doi.org/10.1001/jamanetworkopen.2022.18307) (PRECISE baseline; 3,067 adults, eight vascular territories; 82.8% multiterritorial plaque and 13.4% multiterritorial stenosis, not symptomatic disease prevalence)

* **[Eur. Heart J. 2022]** Panvascular medicine: an emerging discipline focusing on atherosclerotic diseases, [website](https://doi.org/10.1093/eurheartj/ehac448) (disciplinary framework)

* **[The Innovation 2023]** Unwavering excellence: How to be a competent cardiovascular doctor in “panvascular medicine +”, [website](https://doi.org/10.1016/j.xinn.2023.100489) (multidisciplinary framework)

* **[Cardiol. Plus 2024]** Pan-vascular disease: what we have done in the past and what we can do in the future?, [website](https://doi.org/10.1097/CP9.0000000000000078) (editorial)

* **[Natl. Med. J. China 2024]** Chinese expert consensus on antithrombotic therapy of panvascular diseases (2024 edition), [website](https://doi.org/10.3760/cma.j.cn112137-20231101-00959) (Chinese consensus)

* **[Eur. Heart J. 2024]** 2024 ESC Guidelines for the management of peripheral arterial and aortic diseases, [website](https://doi.org/10.1093/eurheartj/ehae179) (clinical guideline; includes polyvascular disease)

* **[Postgrad. Med. J. 2026]** A clinical staging system for panvascular disease, [website](https://doi.org/10.1093/postmj/qgaf151) (proposed four-stage disease framework; not a validated staging system)

* **[J. Stroke Cerebrovasc. Dis. 2026]** Serum lipid profiles and the burden of polyvascular atherosclerosis: a cross-sectional CTA-based study in a Chinese cohort, [website](https://doi.org/10.1016/j.jstrokecerebrovasdis.2026.108715) (BHC-C registry subset; 719 patients with combined coronary, extracranial and intracranial CTA)

## 1.1 Coronary Intervention - 冠状动脉介入

* **[NEJM 2009]** Fractional Flow Reserve versus Angiography for Guiding Percutaneous Coronary Intervention, [website](https://doi.org/10.1056/NEJMoa0807611) (FAME; multicenter RCT, 1,005 patients)

* **[NEJM 2018]** Five-Year Outcomes with PCI Guided by Fractional Flow Reserve, [website](https://doi.org/10.1056/NEJMoa1803538) (FAME 2; randomized comparison, 888 patients)

* **[Eur. Heart J. 2024]** 2024 ESC Guidelines for the management of chronic coronary syndromes, [website](https://doi.org/10.1093/eurheartj/ehae177) (clinical guideline)

* **[Circulation 2025]** 2025 ACC/AHA/ACEP/NAEMSP/SCAI Guideline for the Management of Patients With Acute Coronary Syndromes: A Report of the American College of Cardiology/American Heart Association Joint Committee on Clinical Practice Guidelines, [website](https://doi.org/10.1161/CIR.0000000000001309) (clinical practice guideline)

* **[NEJM 2026]** Angiography-Derived Fractional Flow Reserve to Guide PCI, [website](https://doi.org/10.1056/NEJMoa2600949) (ALL-RISE noninferiority RCT, 1,930 randomized; angiography-derived vs pressure-wire FFR, nonrobotic)

* **[NEJM 2026]** Angiography-Based Physiology to Guide Coronary Revascularization, [website](https://doi.org/10.1056/NEJMoa2601841) (FAST III noninferiority RCT, 2,211 assessed for primary endpoint; nonrobotic)

* **[NEJM 2026]** Coronary CT Angiography versus Intravascular Ultrasound Guidance for PCI, [website](https://doi.org/10.1056/NEJMoa2610771) (P4 noninferiority RCT, 1,105 randomized; 12-month target-vessel failure; nonrobotic, online ahead of print)

## 1.2 Neurovascular Intervention - 神经血管介入

* **[Lancet 2016]** Endovascular thrombectomy after large-vessel ischaemic stroke: a meta-analysis of individual patient data from five randomised trials, [website](https://doi.org/10.1016/S0140-6736(16)00163-X) (HERMES; individual-patient-data meta-analysis)

* **[NEJM 2018]** Thrombectomy 6 to 24 Hours after Stroke with a Mismatch between Deficit and Infarct, [website](https://doi.org/10.1056/NEJMoa1706442) (DAWN; RCT)

* **[NEJM 2018]** Thrombectomy for Stroke at 6 to 16 Hours with Selection by Perfusion Imaging, [website](https://doi.org/10.1056/NEJMoa1713973) (DEFUSE 3; RCT)

* **[NEJM 2023]** Trial of Endovascular Thrombectomy for Large Ischemic Strokes, [website](https://doi.org/10.1056/NEJMoa2214403) (SELECT2; RCT)

* **[NEJM 2025]** Endovascular Treatment for Stroke Due to Occlusion of Medium or Distal Vessels, [website](https://doi.org/10.1056/NEJMoa2408954) (DISTAL RCT, 543 participants; no improvement in 90-day disability versus medical therapy alone)

* **[NEJM 2025]** Endovascular Treatment of Stroke Due to Medium-Vessel Occlusion, [website](https://doi.org/10.1056/NEJMoa2411668) (ESCAPE-MeVO RCT, 530 participants; no improved 90-day outcome)

* **[Radiology 2025]** Stent-Assisted Angioplasty in Symptomatic Intracranial Stenosis without Adjacent Branch Atheromatous Disease: A Randomized Trial with Patients Selected by Using Three-Dimensional Rotational Angiography, [website](https://doi.org/10.1148/radiol.243860) (150 randomized; stenting vs medical therapy; no significant difference in primary clinical composite endpoint)

* **[NEJM 2026]** Endovascular Treatment of Medium-Vessel-Occlusion Strokes, [website](https://doi.org/10.1056/NEJMoa2514120) (ORIENTAL-MeVO RCT, 563 participants with moderate-to-severe deficits; greater functional independence, higher symptomatic intracranial hemorrhage risk)

* **[Stroke 2026]** 2026 Guideline for the Early Management of Patients With Acute Ischemic Stroke: A Guideline From the American Heart Association/American Stroke Association, [website](https://doi.org/10.1161/STR.0000000000000513) (clinical guideline)

## 1.3 Aortic and Peripheral Vascular Intervention - 主动脉及外周血管介入

* **[NEJM 2014]** Stenting and Medical Therapy for Atherosclerotic Renal-Artery Stenosis, [website](https://doi.org/10.1056/NEJMoa1310753) (CORAL; 947 randomized, 931 analyzed; no significant primary composite benefit of stenting added to medical therapy)

* **[Lancet 2016]** Endovascular versus open repair of abdominal aortic aneurysm in 15-years' follow-up of the UK endovascular aneurysm repair trial 1 (EVAR trial 1): a randomised controlled trial, [website](https://doi.org/10.1016/S0140-6736(16)31135-7) (RCT, 1,252 patients)

* **[Hypertension 2022]** Revascularization for Renovascular Disease: A Scientific Statement From the American Heart Association, [website](https://doi.org/10.1161/HYP.0000000000000217) (clinical scientific statement on selected renovascular disease presentations)

* **[NEJM 2022]** Surgery or Endovascular Therapy for Chronic Limb-Threatening Ischemia, [website](https://doi.org/10.1056/NEJMoa2207899) (BEST-CLI; RCT, 1,830 patients in two cohorts)

* **[Eur. J. Vasc. Endovasc. Surg. 2024]** European Society for Vascular Surgery (ESVS) 2024 Clinical Practice Guidelines on the Management of Abdominal Aorto-Iliac Artery Aneurysms, [website](https://doi.org/10.1016/j.ejvs.2023.11.002) (clinical guideline)

* **[Eur. J. Vasc. Endovasc. Surg. 2025]** Editor's Choice – European Society for Vascular Surgery (ESVS) 2025 Clinical Practice Guidelines on the Management of Diseases of the Mesenteric and Renal Arteries and Veins, [website](https://doi.org/10.1016/j.ejvs.2025.06.010)

## 1.4 Transcatheter Structural Heart Intervention - 经导管结构性心脏病介入

* **[NEJM 2018]** Percutaneous Repair or Medical Treatment for Secondary Mitral Regurgitation, [website](https://doi.org/10.1056/NEJMoa1805374) (MITRA-FR; RCT, 304 patients)

* **[NEJM 2018]** Transcatheter Mitral-Valve Repair in Patients with Heart Failure, [website](https://doi.org/10.1056/NEJMoa1806640) (COAPT; RCT)

* **[NEJM 2019]** Transcatheter Aortic-Valve Replacement with a Balloon-Expandable Valve in Low-Risk Patients, [website](https://doi.org/10.1056/NEJMoa1814052) (PARTNER 3; RCT, 1,000 patients)

* **[NEJM 2023]** Transcatheter Repair for Patients with Tricuspid Regurgitation, [website](https://doi.org/10.1056/NEJMoa2300525) (TRILUMINATE Pivotal RCT, 350 patients; hierarchical composite favored TEER, primarily quality of life; nonrobotic)

* **[NEJM 2023]** Transcatheter Aortic-Valve Replacement in Low-Risk Patients at Five Years, [website](https://doi.org/10.1056/NEJMoa2307447) (PARTNER 3; follow-up of the same randomized cohort)

* **[NEJM 2024]** Transcatheter Valve Repair in Heart Failure with Moderate to Severe Mitral Regurgitation, [website](https://doi.org/10.1056/NEJMoa2314328) (RESHAPE-HF2 RCT, 505 randomized; fewer first or recurrent heart-failure hospitalizations or cardiovascular deaths)

* **[NEJM 2025]** Transcatheter Valve Replacement in Severe Tricuspid Regurgitation, [website](https://doi.org/10.1056/NEJMoa2401918) (TRISCEND II RCT, 400 patients; composite benefit largely symptom and quality-of-life driven; nonrobotic)

* **[NEJM 2025]** Left Atrial Appendage Closure after Ablation for Atrial Fibrillation, [website](https://doi.org/10.1056/NEJMoa2408308) (OPTION RCT, 1,600 patients; noninferior efficacy composite and lower nonprocedural bleeding at 36 months; nonrobotic)

* **[Eur. Heart J. 2025]** 2025 ESC/EACTS Guidelines for the management of valvular heart disease, [website](https://doi.org/10.1093/eurheartj/ehaf194) (clinical guideline)

* **[NEJM 2026]** Left Atrial Appendage Closure or Medical Therapy in Atrial Fibrillation, [website](https://doi.org/10.1056/NEJMoa2513310) (CLOSURE-AF RCT, 888 in primary analysis; noninferiority not demonstrated in high stroke/bleeding-risk population; nonrobotic)

* **[JASE 2026]** Guidelines for the Intraprocedural Imaging for Mitral Valve Transcatheter Edge-to-Edge Repair (M-TEER): Recommendations from the American Society of Echocardiography, [website](https://doi.org/10.1016/j.echo.2026.03.003) (clinical guideline), [correction](https://doi.org/10.1016/j.echo.2026.07.012)

* **[NEJM 2026]** Left Atrial Appendage Closure or Anticoagulation for Atrial Fibrillation, [website](https://doi.org/10.1056/NEJMoa2517213) (CHAMPION-AF RCT, 3,000 randomized; noninferior efficacy composite and less nonprocedural bleeding at 3 years in anticoagulation-eligible patients; nonrobotic)

* **[Europace 2026]** Intracardiac Echocardiography during Invasive Electrophysiological Procedures: a Scientific Statement of the European Heart Rhythm Association of the ESC, and the European Association of Percutaneous Cardiovascular Interventions of the ESC, [website](https://doi.org/10.1093/europace/euag059) (clinical ICE statement covering electrophysiology and left atrial appendage closure; operator workload and automation motivation, not robotic clinical benefit evidence)

* **[J. Thorac. Cardiovasc. Surg. 2026]** Real-World Outcomes after Simplified Mitral Valve Transcatheter Edge-to-Edge Repair under Sole Transesophageal Echocardiographic Guidance, [website](https://doi.org/10.1016/j.jtcvs.2026.07.018) (online-first; retrospective comparison, 386 patients (TEE only 286 vs TEE plus fluoroscopy 100); nonrobotic)

* **[NEJM 2026]** Tricuspid-Valve Intervention in Heart Failure, [website](https://doi.org/10.1056/NEJMoa2606934) (TRIC-I-HF RCT, 360 randomized; improved hierarchical 1-year outcome and reduced death or HF hospitalization through 3 years; nonrobotic)

* **[NEJM 2026]** TAVR in Patients with Moderate Aortic Stenosis with At-Risk Features, [website](https://doi.org/10.1056/NEJMoa2607326) (PROGRESS RCT, 744 randomized; 2-year death or HF event 16.7% vs 23.9% with clinical surveillance; nonrobotic)

<section id="info"></section>

# 2. Embodied Intelligence in Medical Robotics - 医疗机器人具身智能

* **[CUHK Qi DOU's Team 2021-now]** SurRoL: RL Centered and dVRK Compatible Platform for Surgical Robot Learning, [website](https://med-air.github.io/SurRoL/)

* **[Nat. Rev. Phy. 2022]** A concise guide to modelling the physics of embodied intelligence in soft robotics, [website](https://www.nature.com/articles/s42254-022-00481-z)

* **[RAL 2022]** Open Simulation Environment for Learning and Practice of Robot-Assisted Surgical Suturing, [website](https://ieeexplore.ieee.org/abstract/document/9697399)

* **[IROS 2022]** GESRsim: Gastrointestinal Endoscopic Surgical Robot Simulator, [website](https://ieeexplore.ieee.org/abstract/document/9982138)

* **[RAM 2023]** Learning-based control strategies for soft robots: Theory, achievements, and future challenges, [website](https://ieeexplore.ieee.org/abstract/document/10136428)
 
* **[RAL 2023]** Towards Human-Robot Collaborative Surgery: Trajectory and Strategy Learning in Bimanual Peg Transfer, [website](https://ieeexplore.ieee.org/abstract/document/10149474)

* **[RAL 2023]** Learning Needle Pick-and-Place Without Expert Demonstrations, [website](https://ieeexplore.ieee.org/abstract/document/10100702)

* **[JMLR 2023]** LapGym - An Open Source Framework for Reinforcement Learning in Robot-Assisted Laparoscopic Surgery, [website](https://www.jmlr.org/papers/v24/23-0207.html)

* **[Nat. Med. 2024]** The IDEAL framework for surgical robotics: development, comparative evaluation and long-term monitoring, [website](https://doi.org/10.1038/s41591-023-02732-7)

* **[Nat. Comm. 2024]** AI co-pilot bronchoscope robot, [website](https://www.nature.com/articles/s41467-023-44385-7)

* **[Arxiv 2024.6]** SurgicAI: A Hierarchical Platform for Fine-Grained Surgical Policy Learning and Benchmarking, [website](https://arxiv.org/abs/2406.13865)

* **[Arxiv 2024.9]** Safe Navigation for Robotic Digestive Endoscopy via Human Intervention-based Reinforcement Learning, [website](https://arxiv.org/abs/2409.15688)

* **[TASE 2024]** Data-Driven Methods Applied to Soft Robot Modeling and Control: A Review, [website](https://ieeexplore.ieee.org/abstract/document/10477253)

* **[CoRL 2024]** Surgical Robot Transformer: Imitation Learning for Surgical Tasks, [website](https://surgical-robot-transformer.github.io/)

* **[UoT & NVIDIA ICRA 2024]** ORBIT-Surgical: An Open-Simulation Framework for Learning Surgical Augmented Dexterity, [website](https://orbit-surgical.github.io/)

* **[JHU & UCSD ICRA 2024]** Surgical Gym: A high-performance GPU-based platform for surgical robot learning, [website](https://github.com/SamuelSchmidgall/SurgicalGym)

* **[ICRA 2024]** A User-Centered Shared Control Scheme with Learning from Demonstration for Robotic Surgery, [website](https://ieeexplore.ieee.org/abstract/document/10611089)

* **[CVPRw 2024]** Creating a Digital Twin of Spinal Surgery: A Proof of Concept, [website](https://openaccess.thecvf.com/content/CVPR2024W/DCAMI/html/Hein_Creating_a_Digital_Twin_of_Spinal_Surgery_A_Proof_of_CVPRW_2024_paper.html)

* **[TASE 2024]** Sim2Real Rope Cutting With a Surgical Robot Using Vision-Based Reinforcement Learning, [website](https://ieeexplore.ieee.org/abstract/document/10555544)

* **[RAL 2024]** Autonomous Blood Suction for Robot-Assisted Surgery: A Sim-to-Real Reinforcement Learning Approach, [website](https://ieeexplore.ieee.org/abstract/document/10578312)

* **[MICCAI 2024]** Transforming surgical interventions with embodied intelligence for ultrasound robotics, [website](https://link.springer.com/chapter/10.1007/978-3-031-72089-5_66)

* **[TMRB 2024]** Visuomotor Policy Learning for Task Automation of Surgical Robot, [website](https://ieeexplore.ieee.org/abstract/document/10685114)

* **[IROS 2024]** BronchoCopilot: Towards Autonomous Robotic Bronchoscopy via Multimodal Reinforcement Learning, [website](https://ieeexplore.ieee.org/abstract/document/10802152/authors#authors)

* **[IROS 2024]** Towards a Surgeon-in-the-Loop Ophthalmic Robotic Apprentice using Reinforcement and Imitation Learning, [website](https://ieeexplore.ieee.org/abstract/document/10802574)

* **[IROS 2024]** FF-SRL: High Performance GPU-Based Surgical Simulation For Robot Learning, [website](https://ieeexplore.ieee.org/abstract/document/10801658)

* **[IROS 2024]** SuFIA: Language-Guided Augmented Dexterity for Robotic Surgical Assistants, [website](https://ieeexplore.ieee.org/abstract/document/10802053)

* **[Arxiv 2025.3]** Diffusion Stabilizer Policy for Automated Surgical Robot Manipulations, [website](https://arxiv.org/abs/2503.01252)

* **[Nat. Rev. Bioeng. 2025]** Robotic surgery, [website](https://www.nature.com/articles/s44222-025-00294-6)

* **[Nat. Rev. Electr. Eng. 2025]** Innovating robot-assisted surgery through large vision models, [website](https://www.nature.com/articles/s44287-025-00166-6)

* **[Nat. Comm. 2025]** Towards expert-level autonomous carotid ultrasonography with large-scale learning-based robotic system, [website](https://www.nature.com/articles/s41467-025-62865-w)

* **[Arxiv 2025.9]** Contact-Aided Navigation of Flexible Robotic Endoscope Using Deep Reinforcement Learning in Dynamic Stomach, [website](https://arxiv.org/abs/2509.00319)

* **[Inf. Fusion 2025]** From Screens to Scenes: A Survey of Embodied AI in Healthcare, [website](https://doi.org/10.1016/j.inffus.2025.103033)

* **[TMRB 2025]** Towards Autonomous Cardiac Ultrasound Scanning: Combining Physician Expertise and Machine Intelligence, [website](https://ieeexplore.ieee.org/document/10947183/authors#authors)

* **[Science Robotics 2025]** SRT-H: A hierarchical framework for autonomous surgery via language-conditioned imitation learning, [website](https://www.science.org/doi/10.1126/scirobotics.adt5254)

* **[Science Robotics 2025]** Surgical embodied intelligence for generalized task autonomy in laparoscopic robot-assisted surgery, [website](https://www.science.org/doi/10.1126/scirobotics.adt3093)

* **[Science Robotics 2025]** AI search, physician removal: Bronchoscopy robot bridges collaboration in foreign body aspiration, [website](https://www.science.org/doi/10.1126/scirobotics.adt5338)

* **[CoRL 2025]** EndoVLA: Dual-Phase Vision-Language-Action Model for Autonomous Tracking in Endoscopy, [website](https://arxiv.org/abs/2505.15206)

* **[IROS 2025]** Jacobian Exploratory Dual-Phase Reinforcement Learning for Dynamic Endoluminal Navigation of Deformable Continuum Robots, [website](https://arxiv.org/abs/2509.00329)

* **[Arxiv 2025.12]** SurgWorld: Learning Surgical Robot Policies from Videos via World Modeling, [website](https://arxiv.org/abs/2512.23162)

* **[Arxiv 2026.4]** Open-H-Embodiment: A Large-Scale Dataset for Enabling Foundation Models in Medical Robotics, [website](https://arxiv.org/abs/2604.21017), [project](https://open-h.github.io/open-h-embodiment/)

* **[RAL 2026]** Cosmos-Surg-DVRK: World Foundation Model-Based Automated Online Evaluation of Surgical Robot Policy Learning, [website](https://doi.org/10.1109/LRA.2026.3675962), [arXiv](https://arxiv.org/abs/2510.16240) (tabletop policy evaluation pooled r=0.756, mean success bias +15.3 percentage points vs physical trials; exploratory ex vivo 7/9 physical vs 8/9 generated; not equivalent validation)

* **[Arxiv 2026.8]** Surgical WAM: A World-Action Model for Data-Efficient Surgical Robot Learning, [website](https://arxiv.org/abs/2608.11204)

* **[Arxiv 2026.8]** NVIDIA Cosmos-H-Dreams: Real-Time Generative Physics Simulation for Surgical Robotics, [website](https://arxiv.org/abs/2608.24199)

* **[Arxiv 2026.9]** Scanning While Imagining: A Scene-Graph World Model for Robotic Ultrasound Navigation, [website](https://arxiv.org/abs/2609.32837) (CT-supervised anatomical graph prediction; registered phantom navigation)

* **[Arxiv 2026.12]** SlipWM: A Transmission-Aware World Model for Robotic Colonoscopy, [website](https://arxiv.org/abs/2612.08226) (transmission-aware future prediction; held-out recorded episodes with EM-referenced tip motion, not prospective closed-loop validation)

* **[Arxiv 2026.12]** Fully autonomous long-horizon robotic in vivo surgery enabled by structural priors and embodied foundation model, [website](https://arxiv.org/abs/2612.09684) (SharpSurg; three live pigs, five surgeon takeover events; preprint)

* **[Arxiv 2026.12]** Improving Counterfactual Action Faithfulness for Surgical World Models, [website](https://arxiv.org/abs/2612.25474) (SAFE/SurgVerse; command-response and consequence benchmarks, residual motion and false success remain)

* **[RAL 2026]** Execution-Level Correction for Surgical Robot Automation via Residual Policy Learning from Human Interventions, [website](https://doi.org/10.1109/LRA.2026.3749514)

<section id="algorithm"></section>

# 3. Algorithm - 算法理论

Representative general-purpose embodied AI methods relevant to learning, perception–action coupling, cross-embodiment transfer, world models and constraint-aware control. These works are not evidence of clinical safety or efficacy.

* **[RSS 2023]** Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware, [website](https://www.roboticsproceedings.org/rss19/p016.html) (ACT)

* **[RSS 2023]** RT-1: Robotics Transformer for Real-World Control at Scale, [website](https://www.roboticsproceedings.org/rss19/p025.html)

* **[RSS 2023]** Diffusion Policy: Visuomotor Policy Learning via Action Diffusion, [website](https://www.roboticsproceedings.org/rss19/p026.html)

* **[CoRL 2023]** RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control, [website](https://proceedings.mlr.press/v229/zitkovich23a.html)

* **[TPAMI 2023]** Human-Guided Reinforcement Learning With Sim-to-Real Transfer for Autonomous Navigation, [website](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10250993)

* **[ICRA 2024]** Open X-Embodiment: Robotic Learning Datasets and RT-X Models, [website](https://doi.org/10.1109/ICRA57147.2024.10611477)

* **[RSS 2024]** Octo: An Open-Source Generalist Robot Policy, [website](https://roboticsproceedings.org/rss20/p090.html)

* **[RSS 2024]** POLICEd RL: Learning Closed-Loop Robot Control Policies with Provable Satisfaction of Hard Constraints, [website](https://www.roboticsproceedings.org/rss20/p104.html)

* **[RSS 2024]** DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset, [website](https://roboticsproceedings.org/rss20/p120.html)

* **[CoRL 2024]** OpenVLA: An Open-Source Vision-Language-Action Model, [website](https://proceedings.mlr.press/v270/kim25c.html), [project](https://openvla.github.io/) (PMLR proceedings published 2025)

* **[Arxiv 2025.3]** GR00T N1: An Open Foundation Model for Generalist Humanoid Robots, [website](https://arxiv.org/abs/2503.14734)

* **[Nature 2025]** Mastering diverse control tasks through world models, [website](https://doi.org/10.1038/s41586-025-08744-2) (DreamerV3)

* **[Arxiv 2025.4]** π₀.₅: a Vision-Language-Action Model with Open-World Generalization, [website](https://arxiv.org/abs/2504.16054)

* **[Arxiv 2025.6]** V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning, [website](https://arxiv.org/abs/2506.09985)

* **[RSS 2025]** π₀: A Vision-Language-Action Flow Model for General Robot Control, [website](https://roboticsproceedings.org/rss21/p010.html), [project](https://www.physicalintelligence.company/blog/pi0)

* **[RSS 2025]** FAST: Efficient Action Tokenization for Vision-Language-Action Models, [website](https://roboticsproceedings.org/rss21/p012.html)

* **[RSS 2025]** Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets, [website](https://roboticsproceedings.org/rss21/p015.html)

* **[RSS 2025]** Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation, [website](https://roboticsproceedings.org/rss21/p052.html)

* **[ICML 2025]** One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation, [website](https://proceedings.mlr.press/v267/wang25ba.html)

* **[CoRL 2025]** CDP: Towards Robust Autoregressive Visuomotor Policy Learning via Causal Diffusion, [website](https://proceedings.mlr.press/v305/ma25c.html)

* **[Arxiv 2026.1]** Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning, [website](https://arxiv.org/abs/2601.16163)

* **[Arxiv 2026.2]** World Action Models are Zero-shot Policies, [website](https://arxiv.org/abs/2602.15922)

* **[Arxiv 2026.5]** GE-Sim 2.0: A Roadmap Towards Comprehensive Closed-loop Video World Simulators for Robotic Manipulation, [website](https://arxiv.org/abs/2605.27491)

* **[ICML 2026]** Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies, [website](https://proceedings.mlr.press/v306/liang26l.html)

* **[Arxiv 2026.12]** DreamPulse: Multi-Rate RGB-Event Sensing for World Action Models, [website](https://arxiv.org/abs/2612.01440)

* **[Arxiv 2026.12]** SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning, [website](https://arxiv.org/abs/2612.06289) (general multitask robot post-training, simulation and physical bimanual evaluation)

* **[Arxiv 2026.12]** RoboWorld4D: A Coherent 4D World Model Toward Real-Time Scene Forecasting for Robotic Manipulation, [website](https://arxiv.org/abs/2612.23210) (geometric scene forecasting, simulation and physical Franka manipulation)

* **[Arxiv 2026.12]** DexWLA: Scaling Embodied Foundation Models for Agentic Dexterous Manipulation, [website](https://arxiv.org/abs/2612.35449) (hierarchical semantic reasoning and reactive dexterous control; simulation and physical manipulation)

* **[Arxiv 2026.12]** Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting, [website](https://arxiv.org/abs/2612.36153)

* **[Arxiv 2026.12]** PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh, [website](https://arxiv.org/abs/2612.37657)

* **[Arxiv 2026.12]** GRAM: Geometric Relational Action Model for Robotic Manipulation, [website](https://arxiv.org/abs/2612.40603)

* **[Arxiv 2026.12]** Motion World Models for Robot Control, [website](https://arxiv.org/abs/2612.41448)

* **[Arxiv 2026.12]** Teaching World Action Models to Put the Future into Words, [website](https://arxiv.org/abs/2612.42047) (language and video future prediction; RoboLab benchmark)

* **[Arxiv 2026.12]** Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation, [website](https://arxiv.org/abs/2612.23828) (world-model distillation; physical manipulation evaluation)

* **[Arxiv 2026.12]** Grounding Dexterous World Action Models in Physical Representations, [website](https://arxiv.org/abs/2612.24998) (physically grounded video-action representation; simulated and physical manipulation)

* **[Arxiv 2026.12]** WAIM: Scaling Cross-Embodiment Manipulation with World Action Image Models, [website](https://arxiv.org/abs/2612.26898) (cross-embodiment action representation; physical robot tasks)

* **[Arxiv 2026.12]** PreAct: Augmenting Robot-Use Agents with a Counterfactual Physical Reasoning Tool, [website](https://arxiv.org/abs/2612.34891) (force-enhanced world action model; simulated and physical bimanual manipulation)


<section id="robotics"></section>

# 4. Endovascular Robotics - 血管介入手术机器人

* **[JACC 2006]** Remote-Control Percutaneous Coronary Interventions: Concept, Validation, and First-in-Humans Pilot Clinical Trial, [website](https://doi.org/10.1016/j.jacc.2005.09.024) (human pilot, 18 patients)

* **[JACC 2013]** Safety and Feasibility of Robotic Percutaneous Coronary Intervention: PRECISE (Percutaneous Robotically-Enhanced Coronary Intervention) Study, [website](https://doi.org/10.1016/j.jacc.2012.12.045)


* **[J. Endovasc. Ther. 2015]** Feasibility and Safety of Renal and Visceral Target Vessel Cannulation Using Robotically Steerable Catheters During Complex Endovascular Aortic Procedures, [website](https://doi.org/10.1177/1526602815573228) (Magellan; 15 patients, 30/37 target vessels robotically cannulated, 7 manual rescues)

* **[JACC Cardiovasc. Interv. 2016]** Feasibility and Safety of Robotic Peripheral Vascular Interventions: Results of the RAPID Trial, [website](https://doi.org/10.1016/j.jcin.2016.07.002) (prospective single-arm trial, 20 patients)

* **[Eur. J. Vasc. Endovasc. Surg. 2017]** Robotic Arch Catheter Placement Reduces Cerebral Embolization During Thoracic Endovascular Aortic Repair (TEVAR), [website](https://doi.org/10.1016/j.ejvs.2016.10.017) (11 patients; within-patient comparison, transcranial Doppler surrogate rather than clinical stroke outcome)

* **[JACC Cardiovasc. Interv. 2017]** Demonstration of the Safety and Feasibility of Robotically Assisted Percutaneous Coronary Intervention in Complex Coronary Lesions: Results of the CORA-PCI Study (Complex Robotically Assisted Percutaneous Coronary Intervention), [website](https://doi.org/10.1016/j.jcin.2017.03.050) (nonrandomized comparison, 315 patients; 334 procedures)

* **[EClinicalMedicine 2019]** Long Distance Tele-Robotic-Assisted Percutaneous Coronary Intervention: A Report of First-in-Human Experience, [website](https://pmc.ncbi.nlm.nih.gov/articles/PMC6833466/)

* **[J. Neurointerv. Surg. 2020]** First-in-human, robotic-assisted neuroendovascular intervention, [website](https://doi.org/10.1136/neurintsurg-2019-015671.rep) (human case report)

* **[Neurosurgery 2021]** First in Man Pilot Feasibility Study in Extracranial Carotid Robotic-Assisted Endovascular Intervention, [website](https://doi.org/10.1093/neuros/nyaa461) (human pilot feasibility study)

* **[IJMRCAS 2022]** Guidewire simulation of endovascular intervention: A systematic review, [website](https://onlinelibrary.wiley.com/doi/abs/10.1002/rcs.2444) **导丝建模**

* **[EuroIntervention 2023]** Evaluation of the R-One robotic system for percutaneous coronary intervention: the R-EVOLUTION study, [website](https://doi.org/10.4244/EIJ-D-22-00642) (prospective single-arm study, 62 patients; technical success 59/62, manual conversion 3/62)

* **[JVIR 2023]** Robot-Assisted Transarterial Chemoembolization of Hepatocellular Carcinoma Using a Coaxial Microcatheter Driving Controller-Responder Robot System: Clinical Pilot Study, [website](https://doi.org/10.1016/j.jvir.2023.06.004) (nonrandomized pilot, 5 robotic vs 5 manual; 4/5 robotic technical success, 8/30 workflow steps robotized)

* **[J. Neurointerv. Surg. 2024]** Evaluation of effectiveness and safety of the CorPath GRX robotic system in endovascular embolization procedures of cerebral aneurysms, [website](https://doi.org/10.1136/jnis-2023-020161) (prospective multicenter study, 117 patients)

* **[JACC Cardiovasc. Interv. 2024]** First-in-Man Experience of Robotic-Assisted Transcatheter Edge-to-Edge Repair With Pure Echo Guidance, [website](https://doi.org/10.1016/j.jcin.2024.03.022)

* **[Stroke Vasc. Neurol. 2024]** Efficacy and safety of a neurointerventional operation robotic assistance system in cerebral angiography, [website](https://doi.org/10.1136/svn-2022-002260) (YDHB-NS01; multicenter RCT, 260 enrolled; 257 completed), [ERASE Ver 2.0 trial protocol](https://doi.org/10.1007/s10143-026-04577-3) (660 planned at 7 centers; no results)

* **[J. Neurointerv. Surg. 2024]** Robotic Diagnostic Cerebral Angiography: A Multicenter Experience of 113 Patients, [website](https://doi.org/10.1136/jnis-2023-020448) (three-center retrospective series, 88/113 without unplanned manual conversion; no manual comparator)

* **[JACC Cardiovasc. Interv. 2024]** First-in-Man Experience of Telerobotic Transcatheter Edge-to-Edge Repair With Pure Echo Guidance, [website](https://doi.org/10.1016/j.jcin.2024.08.026)

* **[Int. J. Cardiovasc. Imaging 2024]** First-in-human robotic-assisted transcatheter mitral edge-to-edge repair for treatment of severe mitral regurgitation, [website](https://doi.org/10.1007/s10554-024-03227-3)

* **[JACC Cardiovasc. Interv. 2025]** First-in-Man Study of Robotic-Assisted Transcatheter Edge-to-Edge Repair, [website](https://doi.org/10.1016/j.jcin.2025.01.437) (single-arm early clinical series, 9 patients, 2 remote; manual sheath placement and clip release; overlap with prior cases unverified)

* **[JAMA Neurol. 2025]** Use of a Robot-Assisted Thrombectomy System in Acute Ischemic Stroke, [website](https://doi.org/10.1001/jamaneurol.2025.0418) (RATIONAL; prospective exploratory series, 10 patients; joystick-controlled thrombectomy stage only; planned manual procedural steps remain)

* **[J. Soc. Cardiovasc. Angiogr. Interv. 2025]** Robotic-Assisted Percutaneous Coronary Intervention: Final Results of the PRECISION and PRECISION GRX Studies, [website](https://doi.org/10.1016/j.jscai.2025.103655) (two prospective single-arm registries, 1,734 procedures; no manual PCI comparator)

* **[J. Geriatr. Cardiol. 2025]** Robot-assisted percutaneous coronary intervention: a prospective, multicenter, randomized controlled, non-inferiority clinical trial, [website](https://doi.org/10.26599/1671-5411.2025.08.008) (ETcath200; 152 randomized; lower operator exposure, longer procedure and fluoroscopy times; planned bedside steps)

* **[Cardiovasc. Revasc. Med. 2026]** Evaluation of the CorPath-GRX technIQ automated movements during robotic-PCI (NAVIGATE GRX study), [website](https://doi.org/10.1016/j.carrev.2025.05.027) (49 patients, 55 vessels; technIQ ON vs OFF, no established clinical advantage)

* **[Chin. Neurosurg. J. 2026]** Clinical validation and literature review of robot-assisted cerebral angiography, [website](https://doi.org/10.1186/s41016-026-00426-w) (nonrandomized YDHB-NS01 comparison, 25 robot vs 25 manual; all completed; total room time and patient dose not significantly different)

* **[JACC Cardiovasc. Interv. 2026]** Fully Teleoperated Peripheral Endovascular Interventions With a Novel Robotic System: A First in Human Study, [website](https://doi.org/10.1016/j.jcin.2025.12.021) (SENTANTE first-in-human, 10 patients; 10 diagnostic and 11 therapeutic procedures; manual device loading and removal, no haptic-off comparator)

* **[Cardiovasc. Intervent. Radiol. 2026]** Clinical Feasibility of Robotic-Assisted Endovascular Visceral Interventions, [website](https://doi.org/10.1007/s00270-025-04340-z) (nonrandomized 18 robotic vs 27 manual; 16/18 robotic navigation successes; 2 unplanned manual conversions)

* **[Cardiovasc. Intervent. Radiol. 2026]** Evaluation of Fully Teleoperated Robotic Endovascular Interventions with Haptic Feedback: The SENTANTE Endovascular Robotic System, [website](https://doi.org/10.1007/s00270-026-04375-w) (preclinical; 6 swine, 18 procedures)

* **[Catheter. Cardiovasc. Interv. 2026]** Feasibility and Safety of the ETcath200 Robotic PCI System for Complex Coronary Lesions: A Prospective Single-Center Study, [website](https://doi.org/10.1002/ccd.70488) (prospective single-arm, 20 patients; 16/20 technical and 20/20 clinical success, 4 manual conversions including 1 guidewire-induced dissection; no comparator)

* **[JVIR 2026]** In Vivo Evaluation of a Disposable Endovascular Robotic System for Arterial Peripheral Vascular Interventions: A Multicenter Feasibility Study, [website](https://doi.org/10.1016/j.jvir.2026.108591) (ACCESS-PVI; prospective single-arm study, 20 patients; 20/20 robotic target-navigation success, not full robotic treatment)

* **[J. Neurointerv. Surg. 2026]** Safety and efficacy of cerebral robot assisted angiography: randomized comparison of robotic versus manual procedures, [website](https://doi.org/10.1136/jnis-2025-023412) (PANVIS-A; multicenter RCT, 130 patients; lower primary-operator radiation dose; diagnostic angiography)

* **[J. Robot. Surg. 2026]** Evaluating the CorPath GRX robotic system in cerebral aneurysm embolization and diagnostic angiography: a systematic review and single-arm meta-analysis, [website](https://doi.org/10.1007/s11701-026-03665-2) (7 studies, 265 patients; pooled single-arm evidence with substantial heterogeneity, not a new trial)

* **[AsiaIntervention 2026]** A randomised clinical trial investigating robotic-assisted percutaneous coronary intervention: the PARTY trial, [website](https://doi.org/10.4244/AIJ-D-25-00066) (148 randomized; primary patient radiation endpoint not significant by intention to treat; lower operator exposure; manual conversion 7/72 robotic assignments)

* **[TIM 2026]** Sensorless Estimation of Distributed Contact Forces for Interventional Guidewires Using a Planar Elastic Rod Model, [website](https://doi.org/10.1109/TIM.2026.3723488)

* **[Nat. Biomed. Eng. 2026]** Iontronic tip-sensing guidewires, [website](https://doi.org/10.1038/s41551-025-01548-9)

* **[AJNR 2026]** Robotic-Assisted versus Manual Diagnostic Cerebral Angiography: Comparative Outcomes and Learning Curve in a Large Single-Institution Cohort, [website](https://doi.org/10.3174/ajnr.A9651) (online-first; retrospective 214 robotic starts vs 636 manual; 39/214 conversions; no significant patient-dose or time difference)

* **[CVIR Endovascular 2026]** Portable endovascular disposable robotic assistant (PEDRA) for image-guided peripheral endovascular interventions: technical feasibility, safety, and future implications, [website](https://doi.org/10.1186/s42155-026-00789-2) (retrospective 20-patient series; all procedures completed, 15/20 fully robotic target selection, 5 hardware-related manual conversions)

* **[Catheter. Cardiovasc. Interv. 2026]** Comparative Outcomes of Robotic-Assisted Versus Manual Percutaneous Coronary Intervention Using a Four-Channel Robotic Platform, [website](https://doi.org/10.1002/ccd.71035) (online-first; pilot, 10 robotic vs 30 manual; dual-wire side-branch protection in 3 robotic cases; procedures longer)

* **[Arxiv 2026.11]** Remote Teleoperation of Endovascular Robots: A Network Emulation Framework for Systematic Performance Evaluation, [website](https://arxiv.org/abs/2611.24280)

* **[Card. Fail. Rev. 2026]** First-in-the-world Remote, Transatlantic Robotic-Guided Thrombectomy in a Perfused Human Cadaveric Model Using the Sentante Endovascular Robotic Platform, [website](https://doi.org/10.15420/cfr.2026.23), [full text](https://discovery.dundee.ac.uk/ws/portalfiles/portal/182280473/CFR_Grunwald_WEB.pdf) (perfused cadaver study, 3 cadavers and 11 procedures; not live-patient evidence)

* **[Adv. Healthcare Mater. 2026]** Magnetically Guided Swelling Hydrogel Coils for Adaptive Embolization of Irregular Aneurysms, [website](https://doi.org/10.1002/adhm.72016)

* **[Cardiovasc. Eng. Technol. 2026]** What Determines the Three-Dimensional Trajectory of Chronic Total Occlusion (CTO) Guidewires? An Engineering Study of the Principles of CTO-guidewire Control, [website](https://doi.org/10.1007/s13239-026-00858-6)

* **[Structural Heart 2027]** Transcontinental Telerobotic Transcatheter Mitral Edge-to-Edge Repair With Pure Echocardiographic Guidance, [website](https://doi.org/10.1016/j.shj.2026.101150)

## 4.1 Magnetic Guidewires and Catheters - 磁控导丝与导管

* **[Catheter. Cardiovasc. Interv. 2008]** A randomized comparison of the magnetic navigation system versus conventional percutaneous coronary intervention, [website](https://doi.org/10.1002/ccd.21674)

* **[Catheter. Cardiovasc. Interv. 2009]** Use of magnetic guidewire navigation in the treatment of lower extremity peripheral vascular disease: Report of the first human clinical experience, [website](https://doi.org/10.1002/ccd.21846)

* **[Soft Robotics 2019]** A Magnetically Controlled Soft Microrobot Steering a Guidewire in a Three-Dimensional Phantom Vascular Network, [website](https://doi.org/10.1089/soro.2018.0019)

* **[Science Robotics 2019]** Ferromagnetic soft continuum robots, [website](https://doi.org/10.1126/scirobotics.aax7329)

* **[Nat. Comm. 2020]** Flow driven robotic navigation of microengineered endovascular probes, [website](https://doi.org/10.1038/s41467-020-20195-z)

* **[Science Robotics 2022]** Telerobotic neurovascular interventions with magnetic manipulation, [website](https://doi.org/10.1126/scirobotics.abg9907)

* **[Adv. Intell. Syst. 2023]** A Magnetically Controlled Guidewire Robot System with Steering and Propulsion Capabilities for Vascular Interventional Surgery, [website](https://doi.org/10.1002/aisy.202300267)

* **[Science Robotics 2024]** Dexterous helical magnetic robot for improved endovascular access, [website](https://doi.org/10.1126/scirobotics.adh0298)

* **[TMech 2025]** Development and Control of a Dual-Mode Magnetic Intravascular Ultrasound Robot for Imaging in Tortuous Blood Vessels, [website](https://doi.org/10.1109/TMECH.2024.3392243)

* **[ICRA 2025]** Image-Based Compliance Control for Robotic Steering of a Ferromagnetic Guidewire, [website](https://doi.org/10.1109/ICRA55743.2025.11128160)

* **[Science Advances 2025]** A magnetically actuated microcatheter with soft rotatable tip for enhanced endovascular access and treatment efficiency, [website](https://doi.org/10.1126/sciadv.adv1682)

* **[J. Vasc. Surg. Cases Innov. Tech. 2025]** In vitro renal artery stenting using a steerable guide wire navigated by a mobile electromagnetic field, [website](https://doi.org/10.1016/j.jvscit.2025.101842)

* **[IROS 2025]** Magnetically Actuated Steerable Catheter with Redundant DoF for Cardiovascular Interventions, [website](https://doi.org/10.1109/IROS60139.2025.11245860)

* **[TASE 2025]** An Ultrasound-Guided Real-Time Automatic Navigation Framework for Magnetic Guidewire Robots to Improve Interventional Surgery, [website](https://doi.org/10.1109/TASE.2025.3615271)

* **[Nat. Comm. 2026]** Magnetically controlled microrobotic system for programmable stiffness tuning and active steering of microcatheters, [website](https://www.nature.com/articles/s41467-025-67638-z)

* **[Science Advances 2026]** Optoacoustically augmented magnetic guidewire for radiation-free minimally invasive therapies, [website](https://doi.org/10.1126/sciadv.aea0201)

* **[RAL 2026]** Design and Actuation of a Multipole Ring Magnet for Navigating Endovascular Magnetic Instruments, [website](https://doi.org/10.1109/LRA.2025.3648609)

* **[TIM 2026]** Intravascular Ultrasound Robot Based on a Permanent Magnet System: Magnetic-Actuated Imaging and Magnetic Localization Navigation, [website](https://doi.org/10.1109/TIM.2026.3670533)

* **[SmartBot 2026]** Design and Control of a Dual-Coil Magnetic Guidewire for Smooth and Adaptive Curvature Steering in Vascular Intervention, [website](https://doi.org/10.1002/smb2.70025)

* **[TMech 2026]** An Attraction-Repulsion Dual-Mode Magnetically Actuated Guidewire for Superselective Navigation in Endovascular Intervention, [website](https://doi.org/10.1109/TMECH.2026.3695292)

* **[Adv. Healthcare Mater. 2026]** Magnetic Control of Intravascular Collaborative Robotic (Cobot) Guidewire: Neurovascular Intervention Studies in Phantom and Swine Models, [website](https://doi.org/10.1002/adhm.71365)

* **[CIS-RAM 2026]** Uncertainty-Resilient Fuzzy Reinforcement Learning for Autonomous Endovascular Navigation of Magnetic Vascular Catheter Robots, [website](https://doi.org/10.1109/CIS-RAM71614.2026.11668487)

* **[J. Vasc. Surg. Cases Innov. Tech. 2026]** In vitro fenestrated endovascular aortic repair deployment and cannulation using an electromagnetically steerable guide wire, [website](https://doi.org/10.1016/j.jvscit.2026.102301)

* **[PLOS ONE 2026]** In vitro contact force evaluation of robotic magnetic navigation catheters; Head to head comparison of different catheters and different settings, [website](https://doi.org/10.1371/journal.pone.0357588)

* **[Actuators 2026]** Hybrid Path Planning and Reinforcement Learning-Based Magnetic Guidewire Navigation in Cardiac Intervention, [website](https://www.mdpi.com/2076-0825/15/10/538)

* **[Sens. Actuators A Phys. 2026]** A magnetically actuated catheter robot integrating forward- and side-looking intravascular ultrasound, [website](https://doi.org/10.1016/j.sna.2026.118396)

* **[AJNR 2026]** Robotic Intracranial Navigation Using a Magnetically Steerable Guidewire: In Vitro Feasibility Study and Comparison of Performance with Standard Devices for Stroke Treatment, [website](https://doi.org/10.3174/ajnr.A9361), [publication record](https://pubmed.ncbi.nlm.nih.gov/42014173/)

* **[Soft Robotics 2026]** A Soft Magnetic Jamming Method Enabling Variable Stiffness and Active Steering for Robotic Catheter, [website](https://doi.org/10.1177/21695172261459211)

## 4.2 Untethered Magnetic Milli-, Micro- and Nanorobots - 无缆磁驱毫米与微纳机器人

* **[EMBC 2007]** Magnetic resonance propulsion, control and tracking at 24 Hz of an untethered device in the carotid artery of a living animal: an important step in the development of medical micro- and nanorobots, [website](https://doi.org/10.1109/IEMBS.2007.4352579)

* **[Science Advances 2020]** Multifunctional surface microrollers for targeted cargo delivery in physiological blood flow, [website](https://pubmed.ncbi.nlm.nih.gov/33022624/)

* **[Science Advances 2021]** Ultrasound Doppler-guided real-time navigation of a magnetic microswarm for active endovascular delivery, [website](https://doi.org/10.1126/sciadv.abe5914)

* **[ACS Nano 2022]** Real-Time Ultrasound Doppler Tracking and Autonomous Navigation of a Miniature Helical Robot for Accelerating Thrombolysis in Dynamic Blood Flow, [website](https://doi.org/10.1021/acsnano.1c07830)

* **[Adv. Intell. Syst. 2022]** Mobile Ultrasound Tracking and Magnetic Control for Long-Distance Endovascular Navigation of Untethered Miniature Robots against Pulsatile Flow, [website](https://doi.org/10.1002/aisy.202100144)

* **[Nat. Comm. 2022]** Adaptive wireless millirobotic locomotion into distal vasculature, [website](https://www.nature.com/articles/s41467-022-32059-9)

* **[Micromachines 2023]** Identification of the Position of a Tethered Delivery Catheter to Retrieve an Untethered Magnetic Robot in a Vascular Environment, [website](https://doi.org/10.3390/mi14040724)

* **[Science Advances 2023]** Swarming magnetic nanorobots bio-interfaced by heparinoid-polymer brushes for in vivo safe synergistic thrombolysis, [website](https://doi.org/10.1126/sciadv.adk7251)

* **[Science Advances 2024]** tPA-anchored nanorobots for in vivo arterial recanalization at submillimeter-scale segments, [website](https://doi.org/10.1126/sciadv.adk8970)

* **[Science Robotics 2024]** Tracking and navigation of a microswarm under laser speckle contrast imaging for targeted delivery, [website](https://doi.org/10.1126/scirobotics.adh1978)

* **[Science Robotics 2024]** Magnetic soft microfiberbots for robotic embolization, [website](https://doi.org/10.1126/scirobotics.adh2479)

* **[Science Robotics 2024]** Human-scale navigation of magnetic microrobots in hepatic arteries, [website](https://doi.org/10.1126/scirobotics.adh8702)

* **[Research 2024]** Thermal and Magnetic Dual-Responsive Catheter-Assisted Shape Memory Microrobots for Multistage Vascular Embolization, [website](https://doi.org/10.34133/research.0339)

* **[Commun. Eng. 2024]** Ex vivo validation of magnetically actuated intravascular untethered robots in a clinical setting, [website](https://www.nature.com/articles/s44172-024-00215-2)

* **[Nat. Mach. Intell. 2025]** Active exploration and reconstruction of vascular networks using microrobot swarms, [website](https://doi.org/10.1038/s42256-025-01012-y)

* **[Science Advances 2025]** Femtosecond laser–assisted printing of hard magnetic microrobots for swimming upstream in subcentimeter-per-second blood flow, [website](https://doi.org/10.1126/sciadv.adw1272)

* **[Science 2025]** Clinically ready magnetic microrobots for targeted therapies, [website](https://pubmed.ncbi.nlm.nih.gov/41231973/)

* **[Bioact. Mater. 2026]** Cocklebur-inspired magnetic nanomotors for targeted thrombus therapy, [website](https://doi.org/10.1016/j.bioactmat.2025.09.029)

* **[Macromol. Biosci. 2026]** Thrombus Removal with Magnetically Actuated Micro-Transformers, [website](https://doi.org/10.1002/mabi.202500652)

* **[Adv. Mater. 2026]** Magnetic Milli-Spinner for Robotic Endovascular Surgery, [website](https://doi.org/10.1002/adma.202508180)

* **[Biomed. Microdevices 2026]** Magnetically-guided, stimuli-responsive microdevices for endovascular therapy, [website](https://doi.org/10.1007/s10544-026-00791-4)

* **[Arxiv 2026.4]** A transformable slender microrobot inspired by nematode parasites for interventional endovascular surgery, [website](https://arxiv.org/abs/2604.13513)

* **[Adv. Mater. 2026]** Liquid Metal Microrobots for Magnetically Guided Transvascular Navigation, [website](https://doi.org/10.1002/adma.202518382)

* **[Adv. Funct. Mater. 2026]** Physiologically Adaptive Soft Millirobot for Atraumatic Endovascular Therapy, [website](https://doi.org/10.1002/adfm.202531400)

* **[Science Advances 2026]** Systemic-to-local nanorobot thrombolysis, [website](https://doi.org/10.1126/sciadv.aed9464)

* **[MethodsX 2026]** Non-survival rat endovascular testbed for early-stage evaluation of untethered magnetic microrobots, [website](https://www.sciencedirect.com/science/article/pii/S221501612600124X)

* **[Microsyst. Nanoeng. 2026]** Ultrasound-guided closed-loop control of magnetic hydrogel microrobots with adaptive gait switching, [website](https://doi.org/10.1038/s41378-026-01372-4)

* **[ACS Nano 2026]** Design and Applications of Magnetically Actuated Microrobots in Endovascular Embolization, [website](https://doi.org/10.1021/acsnano.6c04864)

* **[Science Advances 2026]** Physics-constrained learning framework for trustworthy microrobot navigation autonomy, [website](https://doi.org/10.1126/sciadv.aef7326), [code](https://github.com/jiachizhao/PhysicsConstrainedLearningforMicrorobots)

* **[BioRob 2026]** Dissolvable Sugar-Based Untethered Magnetic Robots Enabling X-Ray-Guided Navigation in Three-Dimensional Vascular Environments, [website](https://doi.org/10.1109/BioRob66782.2026.11681638)

* **[Nat. Biomed. Eng. 2026]** A miniature endovascular soft robot for active blood flow regulation in occluded vessels, [website](https://doi.org/10.1038/s41551-026-01771-y)

* **[Arxiv 2026.8]** Contrast-Free Autonomous Navigation of Untethered Endovascular Microrobots Using Single-Plane Fluoroscopy, [website](https://arxiv.org/abs/2608.30220)

* **[Nat. Mach. Intell. 2026]** Minute-scale training for microrobot navigation, [website](https://doi.org/10.1038/s42256-026-01305-w), [code](https://github.com/yinghansun/mr-nav), [dataset](https://doi.org/10.5281/zenodo.21719761)

* **[Mater. Today Bio 2026]** A magnetic nanorobot with guided aggregation and thrombin-triggered coagulation for endovascular embolization, [website](https://doi.org/10.1016/j.mtbio.2026.103596)

* **[Micromachines 2026]** Magnetically Actuated Hydrogel-Based Microrobotic Structures with X-Ray Visibility for Targeted Drug Delivery in Vascular Environments, [website](https://doi.org/10.3390/mi17101120)

* **[Small Methods 2026]** Design and Navigation of Magnetic Micro/Nanorobotic Swarms in Complex Endovascular Networks: From Swarm Dynamics to Targeted Therapeutics, [website](https://doi.org/10.1002/smtd.71185)

## 4.3 Endovascular Robot Hardware and Mechanism Design - 血管介入机器人本体与硬件设计

This section covers physical endovascular robot platforms, instrument actuation and mechanical transmission, sterile interfaces, steerable guidewires/catheters, continuum and soft robots. Clinical robot-system studies remain above; magnetically steered intravascular tools are in Section 4.1, wireless miniature robots in Section 4.2, sensor and interaction technologies in [Section 7](#multimodal-interaction). Hardware-specific studies need not include learning-based control. The four-channel robotic PCI clinical pilot is listed in [Section 4](#robotics) with the patient comparisons.

* **[Eur. Heart J. 2025]** The foundation and development of China’s National Basic Science Center for panvascular interventional complex systems: pioneering device-vessel suitcordance research, [website](https://doi.org/10.1093/eurheartj/ehaf418) (device–vessel research framework, not a clinical comparison)

### 4.3.1 Proximal Actuation, Drive Mechanisms and Robot Platforms - 近端驱动、执行机构及机器人平台

* **[EuroIntervention 2005]** Concept, design and pre-clinical studies for remote control percutaneous coronary interventions, [website](https://eurointervention.pcronline.com/article/concept-design-and-pre-clinical-studies-for-remote-control-percutaneous-coronary-interventions) (preclinical prototype)

* **[Proc. Inst. Mech. Eng. H 2017]** An assembly-type master–slave catheter and guidewire driving system for vascular intervention, [website](https://doi.org/10.1177/0954411916679328)

* **[Robot. Comput. Integr. Manuf. 2019]** Endovascular intervention robot with multi-manipulators for surgical procedures: Dexterity, adaptability, and practicability, [website](https://doi.org/10.1016/j.rcim.2018.09.004) (bench and porcine validation)

* **[Biosensors 2021]** A Vascular Intervention Assist Device Using Bi-Motional Roller Cartridge Structure and Clinical Evaluation, [website](https://doi.org/10.3390/bios11090329) (bench, animal, and two-patient coronary angiography pilot)

* **[TBME 2021]** An MR-Safe Endovascular Robotic Platform: Design, Control, and Ex-Vivo Evaluation, [website](https://doi.org/10.1109/TBME.2021.3065146) (ex vivo)

* **[TMRB 2023]** The Catheter and Guidewire Operating Systems of Vascular Interventional Surgical Robots: A Systematic Review, [website](https://doi.org/10.1109/TMRB.2023.3272049)

* **[TBME 2023]** In-Vivo Validation of a Novel Robotic Platform for Endovascular Intervention, [website](https://doi.org/10.1109/TBME.2022.3227734) (porcine evaluation)

* **[Med. Biol. Eng. Comput. 2023]** Design and evaluation of vascular interventional robot system for complex coronary artery lesions, [website](https://doi.org/10.1007/s11517-023-02775-5)

* **[IJMRCAS 2024]** Design and evaluation of a wearable vascular interventional surgical robot system, [website](https://doi.org/10.1002/rcs.2616) (phantom and animal evaluation)

* **[Eng. Sci. Technol. Int. J. 2024]** Evolution and current state of robotic catheters for endovascular surgery: A comprehensive review, [website](https://doi.org/10.1016/j.jestch.2024.101789)

* **[TMRB 2024]** Telemanipulated Vascular Intervention System for Minimally Invasive Surgery, [website](https://doi.org/10.1109/TMRB.2024.3473299)

* **[npj Robotics 2025]** Dual Active Tilted Roller Actuation System (DATRAS) with an electromagnetic actuation system for vascular intervention, [website](https://doi.org/10.1038/s44182-025-00023-6)

* **[ASME DMD 2026]** Friction Characterization of a Roller-Drive Mechanism for Robotic Motion Control of Guidewires, [website](https://doi.org/10.1115/DMD2026-1086) (bench characterization of guidewire–catheter friction and roller traction)

* **[Smart Mater. Struct. 2026]** A dual-microgripper biomimetic feeding system for vascular intervention using piezo-actuation and compliant mechanism, [website](https://doi.org/10.1088/1361-665X/ae7b95)

* **[Arxiv 2026.7]** A Compact Top-Loading Robot for Endovascular Interventions: Design, Control and Evaluation, [website](https://arxiv.org/abs/2607.11779)

* **[Ann. Biomed. Eng. 2026.7]** Haptic Portable Robotic Device for Automated Guidewire or Catheter Navigation in Endovascular Procedures, [website](https://doi.org/10.1007/s10439-026-04315-2)

* **[J. Robot. Surg. 2026]** Feasibility of a novel multi-device robotic system for multiple neurointerventional procedures: pre-clinical validation in porcine models, [website](https://doi.org/10.1007/s11701-026-03736-4) (coaxial multi-device platform; three pigs, five procedure types, manual device exchange/loading)

* **[TMech 2026]** LegoBot: Modular, Compact, Device-Agnostic Robot for Endovascular Catheter and Guidewire Manipulation in Stroke Thrombectomy, [website](https://doi.org/10.1109/TMECH.2026.3695773)

* **[IJCARS 2026]** Contactless robotic system for linear catheter advancement using magnetic actuation, [website](https://doi.org/10.1007/s11548-026-03751-8)

* **[IJMRCAS 2026]** A Novel Hybrid Gripper for Endovascular Interventions Using Collaborative Robotic Arms, [website](https://doi.org/10.1002/rcs.70253)

### 4.3.2 Steerable Guidewires, Catheters and Continuum Robots - 可转向导丝导管与连续体机器人

* **[RAL 2020]** Design, Modeling, and Control of a Coaxially Aligned Steerable (COAST) Guidewire Robot, [website](https://doi.org/10.1109/LRA.2020.3004782)

* **[Science Robotics 2021]** Soft robotic steerable microcatheter for the endovascular treatment of cerebral disorders, [website](https://doi.org/10.1126/scirobotics.abf0601) (porcine in vivo validation; handheld hydraulic steering)

* **[TMRB 2022]** Towards the Design and Development of a Robotic Transcatheter Delivery System for Mitral Valve Implant, [website](https://doi.org/10.1109/TMRB.2022.3215522)

* **[RAL 2023]** Telerobotic Transcatheter Delivery System for Mitral Valve Implant, [website](https://doi.org/10.1109/LRA.2023.3265592)

* **[Science Advances 2023]** A multifunctional soft robot for cardiac interventions, [website](https://doi.org/10.1126/sciadv.adi5559)

* **[EMBC 2024]** Teleoperated Navigation of a Robotically Steerable Guidewire under Fluoroscopy in a Flow Environment, [website](https://doi.org/10.1109/EMBC53108.2024.10782920)

* **[RAL 2024]** Design and Modeling of a Compact Spooling Mechanism for the COAST Guidewire Robot, [website](https://doi.org/10.1109/LRA.2024.3447466)

* **[Sci. Rep. 2024]** Design, analysis, and demonstration of the COAST guidewire robot with middle tube rotation for endovascular interventions, [website](https://doi.org/10.1038/s41598-024-75871-7)

* **[npj Robotics 2025]** A variable stiffness robotically steerable guidewire for endovascular interventions, [website](https://doi.org/10.1038/s44182-025-00029-0)

* **[TMRB 2025]** Serially-Connected Soft Continuum Robots for Endovascular Emergencies, [website](https://doi.org/10.1109/TMRB.2025.3583160) (benchtop vascular model)

* **[RAL 2025]** Towards a Tendon-Driven Robotically Steerable Guidewire with a Retractable Distal Balloon, [website](https://doi.org/10.1109/LRA.2025.3590303)

* **[Arxiv 2025.12]** Evaluating the Navigation Capabilities of a Modified COAST Guidewire Robot in an Anatomical Phantom Model, [website](https://arxiv.org/abs/2512.13477)

* **[Arxiv 2026.2]** An Anatomy-Specific Guidewire Shaping Robot for Improved Vascular Navigation, [website](https://arxiv.org/abs/2602.04050)

* **[TMech 2026]** On Integrating Friction Dynamics Into Cosserat Models for Tendon-Driven Continuum Manipulators, [website](https://doi.org/10.1109/TMECH.2026.3694254) (early access; dynamic tendon-sheath friction bench model on two commercial cardiac catheters)

* **[Arxiv 2026.7]** Development of a Handheld Actuation Mechanism for a Tendon-driven Robotically Steered Guidewire, [website](https://arxiv.org/abs/2607.24629)

* **[Arxiv 2026.7]** Modular Robotic Catheters for Endovascular Aneurysm Repair, [website](https://arxiv.org/abs/2607.25807)

* **[Ann. Biomed. Eng. 2026]** MitraNav: Design and Modeling of a Robotic System for Transseptal Mitral Valve Replacement with Dock Catheter Task-Space Control, [website](https://doi.org/10.1007/s10439-026-04154-1)

* **[SmartBot 2026]** Beyond Dexterity: Navigating the Trade-Offs of Steerable Catheter- and Guidewire-Based Endovascular Robotics for Clinical Applications, [website](https://doi.org/10.1002/smb2.70075) (review of clinically relevant hardware design trade-offs)

* **[npj Biomed. Innov. 2026]** Handheld-controlled multi-directional bending guidewire prototype for endovascular navigation, [website](https://doi.org/10.1038/s44385-026-00116-3)

* **[Adv. Mater. 2026]** Acoustic Micro-Guidewire With Imaging-Guided Steering for Interventional Therapy, [website](https://doi.org/10.1002/adma.76182) (online-first; acoustic steering and microvascular network navigation, preclinical)

* **[Arxiv 2026.12]** Design, Modeling, and Experimental Characterization of a Robotic Transcatheter Delivery System for Aortic Valve Replacement, [website](https://arxiv.org/abs/2612.49455) (open-loop bench TAVR delivery prototype with direction-dependent hysteresis; no valve deployment or anatomical testing)

* **[Arxiv 2026.12]** Towards the Design and Modeling of a Portable Robotically Steerable Guidewire, [website](https://arxiv.org/abs/2612.49597) (4-DOF prototype; EM-referenced bench prediction, combined-motion RMSE 1.44 mm with inner tube retracted; no vascular navigation validation)

<section id="paper_list"></section>

# 5. Paper Lists regarding Endovascular Robot Navigation - 血管介入机器人自主导航论文列表


* **[IJCARS 2022]** Automated catheter tip repositioning for intra-cardiac echocardiography, [website](https://doi.org/10.1007/s11548-022-02631-1) (clinician-bookmarked view recovery via motor-state graph; phantom and four animal experiments, 45 recovery tests; not human robotic validation)

* **[IJCARS 2022]** Learning-based autonomous vascular guidewire navigation without human demonstration in the venous system of a porcine liver, [website](https://doi.org/10.1007/s11548-022-02646-8)

* **[J. Comput. Des. Eng. 2022]** Learning-based catheter and guidewire-driven autonomous vascular intervention robotic system for reduced repulsive force, [website](https://academic.oup.com/jcde/article/9/5/1549/6652902)

* **[TIE 2023]** CASOG: Conservative actor-critic with smooth gradient for skill learning in robot-assisted intervention, [website](https://ieeexplore.ieee.org/abstract/document/10254299)

* **[Front. Hum. Neurosci. 2023]** Artificial intelligence in the autonomous navigation of endovascular interventions: a systematic review, [website](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2023.1239374/full)

* **[TRO 2023]** Autonomous navigation for robot-assisted intraluminal and endovascular procedures: A systematic review, [website](https://ieeexplore.ieee.org/abstract/document/10124062/)

* **[ISMR 2024]** Using Neural Networks to Model Hysteretic Kinematics in Tendon-Actuated Continuum Robots, [website](https://ieeexplore.ieee.org/document/10585775/), [arXiv](https://arxiv.org/abs/2404.07168)

* **[IJCARS 2024]** Autonomous navigation of catheters and guidewires in mechanical thrombectomy using inverse reinforcement learning, [website](https://doi.org/10.1007/s11548-024-03208-w)

* **[Arxiv 2024.11]** Robotic transcatheter tricuspid valve replacement with hybrid enhanced intelligence: a new paradigm and first-in-vivo study, [website](https://arxiv.org/abs/2411.12478)

* **[TMRB 2024]** Model-Based Offline Reinforcement Learning for Autonomous Delivery of Guidewire, [website](https://ieeexplore.ieee.org/document/10542446)

* **[TMRB 2024]** CathSim: An Open-Source Simulator for Endovascular Intervention, [website](https://airvlab.github.io/cathsim/)

* **[TMech 2024]** Transferring Virtual Surgical Skills to Reality: AI Agents Mastering Surgical Decision-Making in Vascular Interventional Robotics, [website](https://ieeexplore.ieee.org/abstract/document/10598392)

* **[IROS 2024]** Autonomous Guidewire Navigation in Dynamic Environments, [website](https://ieeexplore.ieee.org/abstract/document/10801651)

* **[RAL 2025]** Comparison of Classical, Neural Network and Hybrid Models for Hysteretic Single-tendon Catheter Kinematics, [website](https://doi.org/10.1109/LRA.2024.3504321)

* **[TBME 2025.2]** Imitation Learning for Path Planning in Cardiac Percutaneous Interventions, [website](https://ieeexplore.ieee.org/abstract/document/10887073/)

* **[TMRB 2025.3]** Model-Based Position Control of a Tendon-driven Variable-Length Continuum Robot for Minimally Invasive Mitral Valve Repair, [website](https://ieeexplore.ieee.org/abstract/document/10924216)

* **[TASE 2025.3]** Sim2Real Learning with Domain Randomization for Autonomous Guidewire Navigation in Robotic-Assisted Endovascular Procedures, [website](https://ieeexplore.ieee.org/abstract/document/10945450/)

* **[ICRA 2025]** VascularPilot3D: Toward a 3D Fully Autonomous Navigation for Endovascular Robotics, [website](https://ieeexplore.ieee.org/abstract/document/11127370)

* **[ICRA 2025]** Sim4EndoR: A Reinforcement Learning Centered Simulation Platform for Task Automation of Endovascular Robotics, [website](https://doi.org/10.1109/ICRA55743.2025.11128596), [arXiv](https://arxiv.org/abs/2504.05330)

* **[IROS 2025]** SplineFormer: An Explainable Transformer Network for Autonomous Endovascular Navigation, [website](https://doi.org/10.1109/IROS60139.2025.11246898)

* **[Front. Robot. AI 2025]** Towards autonomous robot-assisted transcatheter heart valve implantation: in vivo teleoperation and phantom validation of AI-guided positioning, [website](https://doi.org/10.3389/frobt.2025.1650228)

* **[TMRB 2025]** Experience-Based Fuzzy Logic Framework for Robot-Assisted Endovascular Intervention, [website](https://ieeexplore.ieee.org/abstract/document/11145181)

* **[Comput. Biol. Med. 2025]** Learning-Based Autonomous Navigation, Benchmark Environments and Simulation Framework for Endovascular Interventions, [website](https://doi.org/10.1016/j.compbiomed.2025.110844)

* **[IJCARS 2025]** A simulation environment for robot-assisted endovascular interventions, [website](https://doi.org/10.1007/s11548-025-03458-2)

* **[MedComm 2025]** Unleashing the Potential: First-in-Human Evaluation of Automatic Robotic-Assisted Endovascular Aortic Repair for Standardized Therapies, [website](https://doi.org/10.1002/mco2.70489)

* **[J. Am. Heart Assoc. 2026]** A Position Statement on Endovascular Models and Effectiveness Metrics for Mechanical Thrombectomy Navigation, on Behalf of the Stakeholder Taskforce for Artificial Intelligence–Assisted Robotic Thrombectomy (START), [website](https://doi.org/10.1161/JAHA.125.044931)

* **[TMech 2026]** Compact Design and Image-Space Pose Control of a Robot for Tendon-Driven Concentric Catheters in Mitral Repair Interventions, [website](https://doi.org/10.1109/TMECH.2025.3602061)

* **[TFS 2026]** Multiagent Fuzzy Reinforcement Learning With LLM for Cooperative Navigation of Endovascular Robotics, [website](https://doi.org/10.1109/TFUZZ.2025.3585934)

* **[RAL 2026]** Toward AI Autonomous Navigation for Mechanical Thrombectomy Using Hierarchical Modular Multi-Agent Reinforcement Learning (HM-MARL), [website](https://ieeexplore.ieee.org/abstract/document/11395986)

* **[TMech 2026]** Robotic Steerable Sheath for Left Atrial Appendage Occlusion, [website](https://doi.org/10.1109/TMECH.2026.3689692)

* **[ICRA 2026]** Vision-Based Reasoning with Topology-Encoded Graphs for Anatomical Path Disambiguation in Robot-Assisted Endovascular Navigation, [website](https://doi.org/10.1109/ICRA57385.2026.11697225)

* **[Arxiv 2026.6]** Vision-Language Procedural Reasoning for Context-Aware Reward Modeling of Robotic Endovascular Guidewire Navigation, [website](https://arxiv.org/abs/2606.30698)

* **[ICRA 2026]** Sample-Efficient Learning with Online Expert Correction for Autonomous Catheter Steering in Endovascular Bifurcation Navigation, [website](https://ieeexplore.ieee.org/abstract/document/11696341)

* **[Inf. Fusion 2026]** A hierarchical information policy fusion framework with multimodal large language models for autonomous guidewire navigation in endovascular procedures, [website](https://www.sciencedirect.com/science/article/pii/S1566253525011777)

* **[IJCARS 2026]** Catheter monitoring in intelligent endovascular navigation systems: interactive simulations and mixed reality for enhanced navigational awareness, [website](https://doi.org/10.1007/s11548-026-03731-y)

* **[Arxiv 2026.7]** Learning Expert Strategy for Autonomous Robotic Endovascular Intervention via Decoupled Procedural Execution, [website](https://arxiv.org/abs/2607.00066)

* **[TBME 2026]** Autonomous Patient-Specific Geometry-Aware Planning and Control Framework for Robotic Transcatheter Tricuspid Valve Intervention, [website](https://doi.org/10.1109/TBME.2026.3725663)

* **[RAL 2026]** Autonomous Robotic Occluder Deployment With FBG Force Based Assessment in Left Atrial Appendage Closure, [website](https://doi.org/10.1109/LRA.2026.3706927)

* **[Bioengineering 2026]** AI-Driven Robotic PCI: A Perception-to-Action Framework for Coronary Guidewire Control, [website](https://www.mdpi.com/2306-5354/13/8/848)

* **[J. Robot. Surg. 2026]** A robotic simulation platform for fluoroscopy-guided catheter navigation in transcatheter tricuspid valve intervention: system development and proof-of-concept applications, [website](https://doi.org/10.1007/s11701-026-03852-1)

* **[TASE 2026.9]** Perception-Guided Endovascular Navigation via Fuzzy Pose Correction and Short-Horizon Diffusion Policy Learning With In-Vivo Validation, [website](https://ieeexplore.ieee.org/abstract/document/11707691)

* **[MICCAI 2026]** CAG-WM: A Synthetic-Data-Driven Coronary World Model for Autonomous Guidewire Navigation, [website](https://doi.org/10.1007/978-3-032-38236-8_11)

* **[IROS 2026]** Toward Safe Autonomous Robotic Endovascular Interventions using World Models, [website](https://doi.org/10.1109/IROS61738.2026.11777161), [arXiv](https://arxiv.org/abs/2604.20151)

* **[Arxiv 2026.10]** A 2D Image Feedback-Based Autonomous Endovascular Navigation Method: A Perception and Control Framework, [website](https://arxiv.org/abs/2610.21481)

* **[TRO 2026]** Hierarchical Learning Framework for Task-Level Autonomous Intraoperative Image-Guided Robotic Catheterization With In-Vivo Validation, [website](https://doi.org/10.1109/TRO.2026.3747246)

* **[Arxiv 2026.10]** MCP-Net: Real-Time Coronary Perception Network and Topological Analysis for Robotic Guidewire Navigation, [website](https://arxiv.org/abs/2610.37127)

* **[Arxiv 2026.11]** Clinician-AI Collaboration in Endovascular Neurointerventions: In-Vitro User Study of Copilot Assistance Modes for Robotic Navigation Across the Autonomy Spectrum, [website](https://arxiv.org/abs/2611.03446)

* **[Sci. Rep. 2026]** Reinforcement learning enables autonomous microrobot navigation and intervention in simulated blood capillaries, [website](https://doi.org/10.1038/s41598-026-77959-8) (idealized 2D capillary flow/RBC simulation; no physical microrobot validation)

* **[Arxiv 2026.11]** A Prior Knowledge-Based Deep Reinforcement Learning Method Enhancing Autonomous Guidewire Navigation Training Effect for Endovascular Surgeries, [website](https://arxiv.org/abs/2611.37128)

* **[Adv. Intell. Syst. 2026]** Anatomy-Adaptive Kinematics-Informed Path Planning for Robot-Assisted Transcatheter Edge-to-Edge Repair, [website](https://doi.org/10.1002/aisy.70635) (kinematics-informed reinforcement learning in CT-derived static simulation; no physical or clinical validation)

* **[TBME 2026]** Asymmetric Hybrid Control with Behavioral Extraction for Flexible Instrument Elastic Rebound Suppression in Robotic Endovascular Procedures, [website](https://doi.org/10.1109/TBME.2026.3761374), [publication record](https://pubmed.ncbi.nlm.nih.gov/43192023/)

* **[Arxiv 2026.12]** Autonomous Intracardiac Echocardiography View Acquisition by Closed-loop Robotic Control from Catheter-tip Ultrasound, [website](https://arxiv.org/abs/2612.23042) (target-conditioned ultrasound feedback from clinician-set home view; retrospective human perception data from 858 cases, bench, phantom and two pigs; not human robotic validation or action-conditioned world model)

* **[IJMRCAS 2026]** Context-Adaptive Distance-Field-Guided Refinement for Branch-Consistent Reference-Path Planning in Branched Vascular Lumens, [website](https://doi.org/10.1002/rcs.70277), [project page](https://github.com/ca-dfr-project/ca-dfr) (geometric path feasibility across 12 anatomies and exploratory guidewire simulation)

* **[Intell. Robot. 2026]** Guidewire contact force estimation via stereo vision for cerebrovascular intervention, [website](https://doi.org/10.20517/ir.2026.48) (stereo X-ray, registered anatomy and proximal motion history; tip-force phantom validation, 5 Hz image acquisition and 14 ms per-frame computation)

* **[RBME 2026]** Advancing Embodied Intelligence in Robotic-Assisted Endovascular Procedures: A Systematic Review of AI Solutions, [website](https://doi.org/10.1109/RBME.2025.3641383)

* **[TRO 2026]** Bending-Aware Vision Co-Pilot for Intelligent Robotic Assistance in Endovascular Intervention, [website](https://www.ieee-ras.org/news/bending-aware-vision-co-pilot-for-intelligent-robotic-assistance-in-endovascular-intervention/)

* **[RAL 2027]** Toward Autonomous Soft Robotic Endovascular Navigation via Imitation Learning, [website](https://doi.org/10.1109/LRA.2026.3761601), [arXiv](https://arxiv.org/abs/2510.09497) (large-scale planar robot bench experiment with simulated fluoroscopy; novel maze 15/18 vs fixed schedules 10/18 and 9/18, not matched imaging budget; one adapted patient-derived maze 15/20 rollouts with more frequent simulated contrast requests; not clinical validation or dose reduction)

<section id="medical-imaging"></section>

# 6. Medical Imaging for Endovascular Intervention - 血管介入医学影像

## 6.1 Angiography and DSA Datasets - 血管造影与 DSA 数据集

* **[Sci. Data 2024]** Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images, [website](https://doi.org/10.1038/s41597-023-02871-z)

* **[WACV 2025]** CardioSyntax: End-to-End SYNTAX Score Prediction - Dataset Benchmark and Method, [website](https://openaccess.thecvf.com/content/WACV2025/html/Ponomarchuk_CardioSyntax_End-to-End_SYNTAX_Score_Prediction_-_Dataset_Benchmark_and_Method_WACV_2025_paper.html), [dataset](https://zenodo.org/records/14005818)

* **[Expert Syst. 2025]** CADICA: A new dataset for coronary artery disease detection by using invasive coronary angiography, [website](https://doi.org/10.1111/exsy.13708)

* **[Arxiv 2026.7]** A Multi-Center Dataset and Benchmark for SYNTAX Segmentation of Coronary Angiograms, [website](https://arxiv.org/abs/2607.22139), [dataset](https://zenodo.org/records/19958730), [code](https://github.com/cvlab-ai/cardiag-benchmark) (accepted as an oral at WACV 2027; [official program](https://wacv.thecvf.com/Conferences/2027/Orals))

* **[Comput. Methods Programs Biomed. 2026]** AngioCAD: A public x-ray angiography dataset and an adaptive fusion framework for stenosis detection, [website](https://doi.org/10.1016/j.cmpb.2026.109368)

## 6.2 Device Detection, Segmentation and Tracking - 器械识别、分割与跟踪

* **[MICCAI 2010]** A Machine Learning Approach for Deformable Guide-Wire Tracking in Fluoroscopic Sequences, [website](https://doi.org/10.1007/978-3-642-15711-0_43)

* **[MICCAI 2010]** Guide-Wire Extraction through Perceptual Organization of Local Segments in Fluoroscopic Images, [website](https://doi.org/10.1007/978-3-642-15711-0_55)

* **[Med. Eng. Phys. 2010]** Guidewire tracking during endovascular neurosurgery, [website](https://doi.org/10.1016/j.medengphy.2010.05.006)

* **[TMI 2013]** Interventional Tool Tracking Using Discrete Optimization, [website](https://doi.org/10.1109/TMI.2012.2228879)

* **[Med. Phys. 2024]** Topology observing 3D device reconstruction from continuous-sweep limited angle fluoroscopy, [website](https://doi.org/10.1002/mp.16954)

* **[Arxiv 2024.8]** CathAction: A Benchmark for Endovascular Intervention Understanding, [website](https://arxiv.org/abs/2408.13126), [MICCAI 2026 clinical expansion](https://endomiccai.github.io/cathation/), [human segmentation training set (143 MB)](https://huggingface.co/datasets/airvlab/CathAction/blob/main/segmentation_human_train.zip)

* **[ACCV 2024]** Guide3D: A Bi-planar X-ray Dataset for Guidewire Segmentation and 3D Reconstruction, [website](https://openaccess.thecvf.com/content/ACCV2024/html/Jianu_Guide3D_A_Bi-planar_X-ray_Dataset_for_Guidewire_Segmentation_and_3D_ACCV_2024_paper.html)

* **[Adv. Intell. Syst. 2025]** Real-Time Guidewire Tip Tracking Using a Siamese Network for Image-Guided Endovascular Procedures, [website](https://doi.org/10.1002/aisy.202500425)

* **[Quant. Imaging Med. Surg. 2025]** Lightweight attention network for guidewire segmentation and localization in clinical fluoroscopic images of vascular interventional surgery, [website](https://qims.amegroups.org/article/view/136604/html)

* **[Comput. Med. Imaging Graph. 2025]** Lightweight wavelet convolutional network for guidewire segmentation, [website](https://doi.org/10.1016/j.compmedimag.2025.102618)

* **[IROS 2025]** Real-Time 3D Guidewire Reconstruction from Intraoperative DSA Images for Robot-Assisted Endovascular Interventions, [website](https://doi.org/10.1109/IROS60139.2025.11246843)

* **[Sensors 2025]** MSLNet and Perceptual Grouping for Guidewire Segmentation and Localization, [website](https://doi.org/10.3390/s25206426), [code](https://github.com/barbua/MSLNet)

* **[Comput. Methods Programs Biomed. 2025]** MitraClip device automated localization in 3D transesophageal echocardiography via deep learning, [website](https://doi.org/10.1016/j.cmpb.2025.109083)

* **[IJCARS 2026]** Catheter detection and segmentation in X-ray images via multi-task learning, [website](https://doi.org/10.1007/s11548-025-03461-7)

* **[IJCARS 2026]** Toward real-time autonomous navigation: transformer-based catheter tip tracking in fluoroscopy, [website](https://doi.org/10.1007/s11548-026-03647-7)

* **[ICMA 2026]** A Multi-Scale U-Net for Guidewire Segmentation in Vascular Interventional Images, [website](https://doi.org/10.1109/ICMA69663.2026.11647488)

* **[J. Imaging Inform. Med. 2026]** A Temporal-Consistency Segmentation-Inpainting Virtual Subtraction for Roadmap Imaging, [website](https://doi.org/10.1007/s10278-026-02211-8)

* **[MICCAI 2026]** RDE-Seg: Role-Disentangled Experts with Residual Routing and Anatomy Constraints for DSA Guidewire Segmentation, [website](https://doi.org/10.1007/978-3-032-38085-2_42)

* **[MICCAI 2026]** VDSB-GWSyn: Diffusion Schrödinger Bridge for Controllable and Anatomically Feasible Guidewire Synthesis in Coronary Angiography, [website](https://doi.org/10.1007/978-3-032-38236-8_56)

* **[npj Biomed. Innov. 2026]** Real-time XR-based 6-DOF catheter tracking enhances cardiac intervention navigation efficiency and depth perception, [website](https://doi.org/10.1038/s44385-026-00122-5)

* **[Scientific Reports 2026]** Innovative electromagnetic catheter tracking using giant magnetoresistive sensors and field-free-point method, [website](https://doi.org/10.1038/s41598-026-79168-9)

* **[Arxiv 2026.12]** A Vision Model for Localisation and Motion Prediction in Autonomous Guidewire Navigation, [website](https://arxiv.org/abs/2612.01074)

* **[Eur. Radiol. Exp. 2026]** Photon-counting CTA for the assessment of intracranial vascular implants: an exploratory comparison with flat panel CTA, [website](https://doi.org/10.1186/s41747-026-00866-0)

## 6.3 Vascular Anatomy Segmentation and Centerlines - 血管解剖分割与中心线提取

### CTA / CCTA - CT 血管成像

* **[Med. Image Anal. 2009]** Standardized evaluation methodology and reference database for evaluating coronary artery centerline extraction algorithms, [website](https://www.sciencedirect.com/science/article/pii/S1361841509000474)

* **[Med. Image Anal. 2019]** Coronary artery centerline extraction in cardiac CT angiography using a CNN-based orientation classifier, [website](https://pubmed.ncbi.nlm.nih.gov/30388501/)

* **[Med. Image Anal. 2022]** Automated segmentation of normal and diseased coronary arteries - The ASOCA challenge, [website](https://pubmed.ncbi.nlm.nih.gov/35334316/)

* **[Comput. Med. Imaging Graph. 2023]** ImageCAS: A large-scale dataset and benchmark for coronary artery segmentation based on computed tomography angiography images, [website](https://www.sciencedirect.com/science/article/pii/S0895611123001052)

* **[Med. Biol. Eng. Comput. 2025]** A continuous-action deep reinforcement learning-based agent for coronary artery centerline extraction in coronary CT angiography images, [website](https://doi.org/10.1007/s11517-025-03284-3)

* **[Comput. Biol. Med. 2026]** Deep generative models for vessel segmentation in CT angiography of the brain, [website](https://doi.org/10.1016/j.compbiomed.2025.111432)

* **[medRxiv 2026.5]** TopBrain Segmentation Challenge for Whole Brain Vessel Anatomy, [website](https://www.medrxiv.org/content/10.64898/2026.05.28.26354312v1.full), [official dataset page](https://topbrain2025.grand-challenge.org/data/)

* **[MLHC 2026]** Scaling up fine-grained intracranial vessel annotations in computed tomography angiography, [website](https://proceedings.mlr.press/v340/lin26a.html)

* **[NEJM AI 2026]** The TopCoW Challenge — Topology-Aware Circle of Willis Segmentation for CT and MR Angiography, [website](https://doi.org/10.1056/AIdbp2500994), [dataset](https://zenodo.org/records/15692630)

* **[Arxiv 2026.8]** ImageCAS-X: a dataset and benchmark for coronary artery segmentation and centerline extraction in coronary CT angiography, [website](https://arxiv.org/abs/2608.30404), [dataset](https://zenodo.org/records/21887809)

* **[MICCAI 2026]** Robust automatic brain vessel segmentation in 3D CTA scans using dynamic 4D-CTA data, [website](https://doi.org/10.1007/978-3-032-38085-2_43)

* **[Comput. Med. Imaging Graph. 2026]** Global–Local Feature Fusion and SIREN-enhanced geometric supervision for coronary artery segmentation in CCTA, [website](https://doi.org/10.1016/j.compmedimag.2026.102809)

* **[Arxiv 2026.11]** Beyond Segmentation: Enriching ImageCAS with Coronary Ostia Landmarks, Rooted Centerline Graphs, and Open-Weight Localization Models, [website](https://arxiv.org/abs/2611.09714)

* **[J. Imaging Inform. Med. 2026]** Fully Automated Segmentation of Chronic Total Occlusion Lesions on Coronary CT Angiography Using Deep Learning, [website](https://doi.org/10.1007/s10278-026-02503-z)

* **[J. Imaging Inform. Med. 2026]** Physics-Informed Implicit Neural Networks for 3D Coronary Artery Reconstruction, [website](https://doi.org/10.1007/s10278-026-02523-9)

* **[Arxiv 2026.11]** An Automated Framework Integrating Deep Learning and Anatomical Reasoning for Cardiac Phenotyping From CCTA, [website](https://arxiv.org/abs/2611.32114)

* **[JACC Adv. 2026]** Fully Automated, Explainable AI Analysis of Coronary CTA Improves Prediction of Major Cardiovascular Events, [website](https://doi.org/10.1016/j.jacadv.2026.103461) (automated centerline, lumen and plaque analysis for prognostic assessment; not intervention guidance)

* **[J. Cardiovasc. Comput. Tomogr. 2026]** Histology-trained, AI-based quantification of coronary plaque burden and composition on CTA validated against NIRS-IVUS, [website](https://doi.org/10.1016/j.jcct.2026.12.001) (prospective paired imaging cohort; plaque characterization, not therapeutic outcome validation)

### DSA / X-Ray Angiography - 数字减影与 X 线血管造影

* **[MICCAI 2016]** Extraction of Coronary Vessels in Fluoroscopic X-Ray Sequences Using Vessel Correspondence Optimization, [website](https://doi.org/10.1007/978-3-319-46726-9_36)

* **[Sci. Rep. 2019]** Deep learning segmentation of major vessels in X-ray coronary angiography, [website](https://doi.org/10.1038/s41598-019-53254-7)

* **[BMC Med. Imaging 2020]** Coronary angiography video segmentation method for assisting cardiovascular disease interventional treatment, [website](https://doi.org/10.1186/s12880-020-00460-9)

* **[Eur. Radiol. Exp. 2020]** 2D perfusion DSA with an open-source, semi-automated, color-coded software for the quantification of foot perfusion following infrapopliteal angioplasty: a feasibility study, [website](https://doi.org/10.1186/s41747-020-00176-z) (5/7 participants analyzed; 2 motion-related exclusions; computed selected-frame and whole-sequence masks, not independent ground truth)

* **[BMC Med. Imaging 2020]** Coronary artery segmentation in angiographic videos utilizing spatial-temporal information, [website](https://doi.org/10.1186/s12880-020-00509-9)

* **[ICCV 2021]** Self-Supervised Vessel Segmentation via Adversarial Learning, [website](https://openaccess.thecvf.com/content/ICCV2021/html/Ma_Self-Supervised_Vessel_Segmentation_via_Adversarial_Learning_ICCV_2021_paper.html)

* **[Int. J. Cardiovasc. Imaging 2023]** Coronary X-ray angiography segmentation using Artificial Intelligence: a multicentric validation study of a deep learning model, [website](https://doi.org/10.1007/s10554-023-02839-5)

* **[Comput. Biol. Med. 2023]** Enhancing percutaneous coronary intervention with heuristic path planning and deep-learning-based vascular segmentation, [website](https://doi.org/10.1016/j.compbiomed.2023.107540)

* **[CVPRW 2024]** Dr-SAM: An End-to-End Framework for Vascular Segmentation, Diameter Estimation, and Anomaly Detection on Angiography Images, [website](https://doi.org/10.1109/CVPRW63382.2024.00518), [code/dataset](https://github.com/vazgenzohranyan/Dr.SAM#benchmark-dataset) (500 static aortoiliac angiograms from two institutions; masks and lesion points; noncommercial research data)

* **[Comput. Med. Imaging Graph. 2024]** CAVE: Cerebral artery–vein segmentation in digital subtraction angiography, [website](https://doi.org/10.1016/j.compmedimag.2024.102392)

* **[Sci. Rep. 2024]** Pretrained subtraction and segmentation model for coronary angiograms, [website](https://www.nature.com/articles/s41598-024-71063-5)

* **[Med. Image Anal. 2024]** DIAS: A dataset and benchmark for intracranial artery segmentation in DSA sequences, [website](https://www.sciencedirect.com/science/article/pii/S1361841524001725) (120 sequences from 60 patients; reference masks for 60 sequences use the union of two arterial-phase annotations, not independent target-frame visible-lumen labels)

* **[Med 2025]** Large-scale pretrained frame generative model enables real-time low-dose DSA imaging: An AI system development and multi-center validation study, [website](https://doi.org/10.1016/j.medj.2024.07.025), [code](https://github.com/ZyoungXu/GenDSA) (GenDSA; technical development and multicenter validation)

* **[Med. Image Anal. 2025]** Deep learning based coronary vessels segmentation in X-ray angiography using temporal information, [website](https://doi.org/10.1016/j.media.2025.103496)

* **[CVPR 2025]** DeNVeR: Deformable Neural Vessel Representations for Unsupervised Video Vessel Segmentation, [website](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_DeNVeR_Deformable_Neural_Vessel_Representations_for_Unsupervised_Video_Vessel_Segmentation_CVPR_2025_paper.html)

* **[IJCARS 2025]** perfDSA: Automatic Perfusion Imaging in Cerebral Digital Subtraction Angiography, [website](https://doi.org/10.1007/s11548-025-03359-4), [code](https://github.com/RuishengSu/perfDSA) (MR CLEAN Registry, 1,006 patients; input artery segmentation and retrospective perfusion analysis, not full vascular tree)

* **[TMI 2025]** DSCA: A Digital Subtraction Angiography Sequence Dataset and Spatio-Temporal Model for Cerebral Artery Segmentation, [website](https://doi.org/10.1109/TMI.2025.3540886) (224 sequences from 58 patients; reference annotations on eight-frame MinIP, not independent target-frame visible-lumen labels)

* **[Comput. Med. Imaging Graph. 2025]** TSNet: Vessel segmentation with sequential frame temporal information in coronary angiography, [website](https://doi.org/10.1016/j.compmedimag.2025.102540)

* **[Nat. Med. 2026]** Generative AI-based low-dose digital subtraction angiography for intra-operative radiation dose reduction: a randomized controlled trial, [website](https://doi.org/10.1038/s41591-025-04042-6), [code](https://github.com/ZrH42/GenDSA-V2), [partial retrospective data](https://github.com/ZrH42/GenDSA_Data) (GenDSA-V2; 1,068-patient neuro/oncologic DSA RCT; lower air kerma and dose-area product; nonrobotic)

* **[Arxiv 2026.1]** Few-Shot Video Object Segmentation in X-Ray Angiography Using Local Matching and Spatio-Temporal Consistency Loss, [website](https://arxiv.org/abs/2601.00988)

* **[Med. Phys. 2026]** Iterative joint learning integrating temporal and geometric information for vessel segmentation in X-ray coronary angiography, [website](https://doi.org/10.1002/mp.70317)

* **[Arxiv 2026.3]** Uncertainty-Aware Concept and Motion Segmentation for Semi-Supervised Angiography Videos, [website](https://arxiv.org/abs/2603.00881)

* **[JBHI 2026]** Self-Supervised X-Ray Coronary Angiography Segmentation with Vessel-Aware Synthesis Learning, [website](https://doi.org/10.1109/JBHI.2026.3685986)

* **[Sci. Rep. 2026]** Wavelet-enhanced spatiotemporal connectivity-preserving network for intracranial artery segmentation in DSA sequences, [website](https://doi.org/10.1038/s41598-026-51440-y)

* **[Med. Image Anal. 2026]** VCC-DSA: A novel vascular consistency constrained DSA imaging model for motion artifact suppression, [website](https://doi.org/10.1016/j.media.2026.104070)

* **[J. Imaging Inform. Med. 2026]** ARIADNE: A Perception-Reasoning Synergy Framework for Trustworthy Coronary Angiography Analysis, [website](https://doi.org/10.1007/s10278-026-02010-1), [code](https://github.com/qimingfan10/ARIADNE)

* **[Eur. Heart J. Digit. Health 2026]** The current state of artificial intelligence-based invasive coronary angiography image analysis: a systematic review, [website](https://doi.org/10.1093/ehjdh/ztag110)

* **[Biomed. Signal Process. Control 2026]** MSA-UNet3+: Multi-Scale Attention UNet3+ with New Supervised Prototypical Contrastive Loss for Coronary DSA Image Segmentation, [website](https://doi.org/10.1016/j.bspc.2026.110539)

* **[Neurocomputing 2026]** TRACS: A generalizable triple attention network for self-supervised coronary vessel segmentation, [website](https://doi.org/10.1016/j.neucom.2026.133748)

* **[MICCAI 2026]** Temporal Phase-Difference Guided Spatiotemporal Learning for DSA Vessel Segmentation, [website](https://papers.miccai.org/miccai-2026/1038-Paper1936.html), [publisher](https://doi.org/10.1007/978-3-032-38085-2_52), [code](https://github.com/kkk123lll/FPD-SegDSA)

* **[MICCAI 2026]** Weakly-Supervised Coronary Artery Segmentation from DSA Sequence via Motion-Aware Modeling, [website](https://papers.miccai.org/miccai-2026/1153-Paper0033.html)

* **[MICCAI 2026]** Modeling Clinical Workflow for SYNTAX Scoring from Coronary Angiography Videos, [website](https://doi.org/10.1007/978-3-032-38091-3_42), [code](https://github.com/VersaceSu7/SYNTAX_score_777)

* **[JBHI 2026]** Point-Supervised Coronary Semantic Segmentation in X-Ray Angiographic Images, [website](https://doi.org/10.1109/JBHI.2026.3670247)

* **[Arxiv 2026.10]** Temporal Diffusion Bridge Model for Vessel Extraction Using Physics-informed Synthetic Data, [website](https://arxiv.org/abs/2610.14105)

* **[Phys. Med. 2026]** Quantitative assessment of video frame interpolation in coronary angiography using a novel spatio-temporal blur metric, [website](https://doi.org/10.1016/j.ejmp.2026.107181), [code](https://github.com/davidcaldwell-medphys/3d_blur_metric)

* **[Front. Radiol. 2026]** Topology-preserving coronary vessel segmentation in X-ray angiography using ResNet50-MASAG-UNet, [website](https://doi.org/10.3389/fradi.2026.1949450)

* **[Bioengineering 2026]** DCD-VMUNet: A Dynamic Multi-Scale and Geometry-Aware Network for Coronary Vessel and Stenosis Segmentation in X-Ray Angiography, [website](https://doi.org/10.3390/bioengineering13101111)

* **[TBME 2026]** Vascular Anatomy-Aware Self-Supervised Pre-Training for X-Ray Angiogram Analysis, [website](https://doi.org/10.1109/TBME.2026.3745895), [AAAI 2026 conference version](https://ojs.aaai.org/index.php/AAAI/article/view/42503), [dataset](https://huggingface.co/datasets/waha2000huang/XA-170K)

* **[Sci. Rep. 2026]** Deep dynamic coronary roadmap guidance in percutaneous coronary intervention: a deep learning approach, [website](https://doi.org/10.1038/s41598-026-75662-2) (retrospective angiography; artery and catheter segmentation with motion compensation)

* **[Biomed. Signal Process. Control 2026]** A progressive teacher–student framework for semi-supervised coronary artery segmentation in X-ray angiography via robust signal refinement, [website](https://doi.org/10.1016/j.bspc.2026.110892) (single-center retrospective study, 120 patients; key-frame labels)

* **[Comput. Methods Programs Biomed. 2026]** AneuSI: A software tool to isolate a region of interest in cerebral aneurysms from full geometrical models, [website](https://doi.org/10.1016/j.cmpb.2026.109525), [code](https://github.com/grupomoccai/AneuSI), [Aneurisk data](https://github.com/permfl/AneuriskData) (3D aneurysm geometry preparation; 103 source cases from 99 patients; 102 processed cases, 714 derived crops not independent samples; dataset CC BY-NC 3.0)

* **[Arxiv 2026.10]** Self-training for cross-centre coronary vessel segmentation in X-ray angiography using pre-contrast frame subtraction, [website](https://arxiv.org/abs/2610.40302)

* **[J. Imaging Inform. Med. 2026]** HTC-SGA Former: A Hybrid Transformer-CNN Network with Self-Guided Attention and a New Boundary-Weighted Adaptive Loss for Coronary DSA Vessel Segmentation, [website](https://doi.org/10.1007/s10278-026-02553-3)

* **[Arxiv 2026.12]** PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos, [website](https://arxiv.org/abs/2612.04932), [code](https://github.com/bigOrange123456789/PIAD) (accepted to AAAI-27 Main Technical Track; per arXiv)

* **[Arxiv 2026.12]** Generative AI Synthesizes Pathology-Preserving Cerebral Angiography Sequences for Downstream Clinical Applications, [website](https://arxiv.org/abs/2612.08180)

* **[Scientific Data 2026]** Towards Comprehensive Coronary Vessel Segmentation: A Fine-grained and Expert-Validated Dataset, [website](https://doi.org/10.1038/s41597-026-08758-z), [code](https://github.com/ruining-gi/CCAP)

* **[Front. Cardiovasc. Med. 2026]** A hospital-agnostic vision foundation model for coronary vessel segmentation and stenosis assessment on invasive coronary angiography, [website](https://doi.org/10.3389/fcvm.2026.1919994)

* **[Pattern Recognit. Lett. 2026]** Segmentation of coronary arteries from DSA via Mamba-based deep learning: Pretrained with generated big data and fine-tuned with real small ones, [website](https://doi.org/10.1016/j.patrec.2026.09.037)

## 6.4 2D–3D Registration and Multi-View Matching - 二维–三维配准与多视角匹配

* **[TMI 2013]** 3D-2D Registration of Cerebral Angiograms: A Method and Evaluation on Clinical Images, [website](https://doi.org/10.1109/TMI.2013.2259844), [dataset](https://lit.fe.uni-lj.si/en/research/resources/3D-2D-GS-CA/)

* **[TMI 2013]** Registration of 3D+t coronary CTA and monoplane 2D+t X-ray angiography, [website](https://pubmed.ncbi.nlm.nih.gov/23392343/)

* **[MICCAI 2014]** Model-Guided Extraction of Coronary Vessel Structures in 2D X-Ray Angiograms, [website](https://doi.org/10.1007/978-3-319-10470-6_74)

* **[IJCARS 2018]** 3D–2D registration in endovascular image-guided surgery: evaluation of state-of-the-art methods on cerebral angiograms, [website](https://doi.org/10.1007/s11548-017-1678-2)

* **[IJCARS 2023]** Automated image fusion during endovascular aneurysm repair: a feasibility and accuracy study, [website](https://doi.org/10.1007/s11548-023-02832-2)

* **[TMI 2024]** 3D/2D Vessel Registration Based on Monte Carlo Tree Search and Manifold Regularization, [website](https://doi.org/10.1109/TMI.2023.3347896)

* **[CVPR 2024]** Intraoperative 2D/3D Image Registration via Differentiable X-ray Rendering, [website](https://openaccess.thecvf.com/content/CVPR2024/html/Gopalakrishnan_Intraoperative_2D3D_Image_Registration_via_Differentiable_X-ray_Rendering_CVPR_2024_paper.html)

* **[Eur. Radiol. Exp. 2024]** Vessel-based CTA-image to spatial anatomy registration using tracked catheter position data: preclinical evaluation of in vivo accuracy, [website](https://doi.org/10.1186/s41747-024-00499-1)

* **[TMI 2025]** Morphology-Based Non-Rigid Registration of Coronary Computed Tomography and Intravascular Images Through Virtual Catheter Path Optimization, [website](https://doi.org/10.1109/TMI.2024.3474053)

* **[Med. Image Anal. 2025]** AutoFOX: An automated cross-modal 3D fusion framework of coronary X-ray angiography and OCT, [website](https://doi.org/10.1016/j.media.2024.103432)

* **[IJCARS 2025]** Improving automatic cerebral 3D-2D CTA-DSA registration, [website](https://doi.org/10.1007/s11548-025-03412-2)

* **[IJCARS 2025]** Spatiotemporally constrained 3D reconstruction from biplanar digital subtraction angiography, [website](https://doi.org/10.1007/s11548-025-03427-9)

* **[MIDL 2026]** GeoReg: Direct biplanar DSA-to-CTA registration with geodesic consistency for acute ischemic stroke, [website](https://proceedings.mlr.press/v315/herten26a.html) (clinical stroke image registration without vessel-specific training data; not procedural outcomes)

* **[MICCAI 2026]** Anatomy-Grounded Synthetic Coronary Angiography for Geometry-Informed Multi-View Matching, [website](https://papers.miccai.org/miccai-2026/0059-Paper6167.html), [publisher](https://doi.org/10.1007/978-3-032-38186-6_1), [code and data](https://github.com/medipixel/GIMM)

* **[MICCAI 2026]** 3D Cerebrovascular Shape Completion from Biplane Angiography and CTA Prior, [website](https://doi.org/10.1007/978-3-032-38186-6_39)

* **[Nature 2026]** Rapid patient-specific neural networks for X-ray to volume registration, [website](https://doi.org/10.1038/s41586-026-11045-x)

* **[Med. Image Anal. 2026]** Two-stage robust 3D CTA–2D DSA alignment via vascular-aware rigid and pyramid-based hierarchical non-rigid registration, [website](https://www.sciencedirect.com/science/article/pii/S1361841526002197)

* **[Arxiv 2026.11]** Every IVUS Frame in Its Place: A Zero-Install Browser Tool for Registering Intravascular Ultrasound to the Coronary Angiogram, and a Path to Angiography-Only Plaque Imaging, [website](https://arxiv.org/abs/2611.28089)

<section id="multimodal-interaction"></section>

# 7. Multimodal Perception and Human–Robot Interaction for Endovascular Intervention - 血管介入多模态感知与人机交互

This section focuses specifically on endovascular intervention: multimodal catheter and guidewire perception, fusion of medical images with shape/force/proprioceptive measurements, haptic interfaces, shared autonomy, and their evaluation. Related robotic systems and navigation studies (including SENTANTE, force-aware control, Bending-Aware Vision Co-Pilot, and clinician–AI copilot user studies) remain in [Sections 4](#robotics) and [5](#paper_list); image-specific methods remain in [Section 6](#medical-imaging).

## 7.1 Multimodal Sensing, Shape and Force Estimation - 多模态传感、形状及力觉估计

Related studies include the planar distributed contact-force estimator in [Section 4](#robotics) and the stereo X-ray plus proximal-motion-history tip-force estimator in [Section 5](#paper_list); neither is a human clinical force validation.

* **[TBME 2011]** MRI-Compatible Intensity-Modulated Force Sensor for Cardiac Catheterization Procedures, [website](https://doi.org/10.1109/TBME.2010.2095853) (direct fiber-optic catheter-tip force sensing; porcine MRI in vivo, not human)

* **[IJCARS 2019]** Fiber optical shape sensing of flexible instruments for endovascular navigation, [website](https://doi.org/10.1007/s11548-019-02059-0)

* **[IROS 2019]** Reconstructing Endovascular Catheter Interaction Forces in 3D using Multicore Optical Shape Sensors, [website](https://doi.org/10.1109/IROS40897.2019.8968448) (rigid phantom with known contact locations; base force reference, not independent local wall-force measurement)

* **[IJMRCAS 2020]** Force calibration for an endovascular robotic system with proximal force measurement, [website](https://doi.org/10.1002/rcs.2045)

* **[IEEE Sensors J. 2021]** Fiber Bragg Grating-Based Force Sensing in Robot-Assisted Cardiac Interventions: A Review, [website](https://ieeexplore.ieee.org/document/9358204/)

* **[IEEE Sensors J. 2021]** Robust Catheter Tracking by Fusing Electromagnetic Tracking, Fiber Bragg Grating and Sparse Fluoroscopic Images, [website](https://doi.org/10.1109/JSEN.2021.3107036)

* **[BMC Surg. 2023]** Multi-mode information fusion navigation system for robot-assisted vascular interventional surgery, [website](https://doi.org/10.1186/s12893-023-01944-5)

* **[RAL 2023]** Simultaneous Shape and Tip Force Sensing for the COAST Guidewire Robot, [website](https://doi.org/10.1109/LRA.2023.3267008)

* **[TMRB 2024]** Image-Based Force Localization and Estimation of a Micro-Scale Continuum Guidewire Robot, [website](https://doi.org/10.1109/TMRB.2024.3349598) (optical camera and model; single-point bench force magnitude reference, not clinical X-ray or multi-contact validation)

* **[TIM 2024]** Deep-Learning-Based Force Sensing Method for a Flexible Endovascular Surgery Robot, [website](https://doi.org/10.1109/TIM.2024.3381290) (robot motion and soft-gripper deformation; operating force/torque in phantom)

* **[RAL 2025]** Sensor-Free Strategy for Estimating Guidewire/Catheter Shape and Contact Force in Endovascular Interventions, [website](https://doi.org/10.1109/LRA.2024.3504236) (model-based phantom evaluation)

* **[RAL 2026]** Dynamic Referencing for 3D Localization of Fiber-Optic Shape Estimation in Endovascular Interventions, [website](https://ieeexplore.ieee.org/document/11299411/)

* **[ICUFN 2026]** From Synchronized Testbed to MaskForceNet: End-to-End Force Estimation for Neurovascular Guidewires, [website](https://doi.org/10.1109/ICUFN69619.2026.11628688) (biplane video and robot kinematic priors; bench force estimation)

* **[Med. Biol. Eng. Comput. 2026]** Visual estimation of guidewire contact forces by integrating multi-scale features and region mask, [website](https://doi.org/10.1007/s11517-026-03690-1) (planar images; predefined contact regions on a printed phantom)

* **[TMRB 2026]** AI-Assisted Guidewire Tracking and Tactile Feedback for MRI-Guided Endovascular Procedures, [website](https://doi.org/10.1109/TMRB.2026.3722332) (MRI-based guidewire tracking and image-based haptic feedback; prototype study)

## 7.2 Human–Robot Interaction, Haptic Feedback and Shared Autonomy - 人机交互、力反馈与共享自主

* **[IROS 2018]** Haptic Feedback and Dynamic Active Constraints for Robot-Assisted Endovascular Catheterization, [website](https://doi.org/10.1109/IROS.2018.8593628) (combined visual/haptic constraints; physical phantom, 10 non-clinical participants)

* **[TRO 2019]** A Novel Robot-Assisted Endovascular Catheterization System With Haptic Force Feedback, [website](https://doi.org/10.1109/TRO.2019.2896763)

* **[ICRA 2020]** Collaborative Robot-Assisted Endovascular Catheterization with Generative Adversarial Imitation Learning, [website](https://doi.org/10.1109/ICRA40945.2020.9196912)

* **[J. Robot. Surg. 2022]** Impact of network performance on remote robotic-assisted endovascular interventions in porcine model, [website](https://doi.org/10.1007/s11701-021-01196-6) (three operators, 65 repeated navigation attempts in one pig; network-delay perception, not full intervention)

* **[Sensors 2023]** A Novel Master–Slave Interventional Surgery Robot with Force Feedback and Collaborative Operation, [website](https://doi.org/10.3390/s23073584)

* **[IJCARS 2023]** Comparative verification of control methodology for robotic interventional neuroradiology procedures, [website](https://doi.org/10.1007/s11548-023-02991-2) (simulator comparison, 9 clinicians; no significant independent haptic on/off effect)

* **[TVCG 2025]** Comparative Analysis of Interactive Modalities for Intuitive Endovascular Interventions, [website](https://doi.org/10.1109/TVCG.2024.3362628) (15-user phantom study; input and display modality comparison)

* **[IEEE Trans. Haptics 2025]** Development of an Intuitive Interface With Haptic Enhancement for Robot-Assisted Endovascular Intervention, [website](https://doi.org/10.1109/TOH.2023.3346479)

* **[CDBME 2025]** Experimental Comparison of Control Methods for Endovascular Robots with Haptic Feedback, [website](https://doi.org/10.1515/cdbme-2025-0314) (12 non-clinical participants in simulation; no significant reduction in peak interaction force)

* **[IJMRCAS 2026]** A Deep Learning-Based Human–Robot Collaborative Navigation Framework for Vascular Interventional Surgery, [website](https://doi.org/10.1002/rcs.70125)

* **[Sens. Actuators A Phys. 2026]** Design and development of a multimodal haptic feedback system for virtual vascular interventional surgery simulation, [website](https://doi.org/10.1016/j.sna.2026.118548) (vibrotactile and electrotactile interface; virtual intervention simulation)

* **[Neuroinformatics 2026]** A Visual Support System for Stent-Assisted Treatment of Cerebral Aneurysms Using 3D Imaging and Augmented Reality, [website](https://doi.org/10.1007/s12021-026-09812-2) (3D image-based stent simulation and AR visualization; not clinical efficacy or robot navigation validation)

* **[Adv. Intell. Syst. 2026]** A Multidimensional Perspective on Network Conditions in Telesurgery, [website](https://doi.org/10.1002/aisy.70546) (magnetic neurovascular teleoperation; optical phantom, 8 engineers)

See also the network emulation study of endovascular teleoperation in [Section 4](#robotics).

## 7.3 Clinical Evidence for Sensor-Guided Endovascular Intervention - 传感引导血管介入临床证据

See also the SENTANTE human teleoperation and haptic-feedback study in [Section 4](#robotics); there was no haptic-off comparison.

* **[Eur. J. Vasc. Endovasc. Surg. 2021]** First in Human Clinical Feasibility Study of Endovascular Navigation with Fiber Optic RealShape (FORS) Technology, [website](https://doi.org/10.1016/j.ejvs.2020.10.016) (prospective feasibility cohort, 22 patients; image guidance, not robot autonomy)

* **[J. Vasc. Surg. 2024]** The effect of Fiber Optic RealShape technology on the reduction of radiation during complex endovascular surgery, [website](https://doi.org/10.1016/j.jvs.2023.11.002) (matched observational comparison, 19 FORS vs 45 conventional cases)

* **[Lancet 2024]** Optical coherence tomography-guided versus angiography-guided percutaneous coronary intervention for patients with complex lesions (OCCUPI): an investigator-initiated, multicentre, randomised, open-label, superiority trial in South Korea, [website](https://doi.org/10.1016/S0140-6736(24)01454-5) (RCT, 1,604 patients; lower 1-year major adverse cardiac events; nonrobotic)

* **[Eur. Heart J. Imaging Methods Pract. 2026]** Artificial intelligence based fusion imaging streamlining mitral transcatheter edge-to-edge repair, [website](https://doi.org/10.1093/ehjimp/qyag048) (51 DeviceGuide-assisted procedures; user questionnaire, no comparator; imaging guidance rather than robot autonomy)

* **[Eur. J. Vasc. Endovasc. Surg. 2026]** Use of Fibre Optic RealShape Technology during Complex Endovascular Aortic Repair: Results of a Transatlantic Registry, [website](https://doi.org/10.1016/j.ejvs.2026.04.029) (prospective multicenter observational registry, 313 complex EVARs; online ahead of print)

* **[NEJM 2026]** Intravascular Ultrasound–Guided or Angiography-Guided Complex High-Risk PCI, [website](https://doi.org/10.1056/NEJMoa2601521) (IVUS-CHIP RCT, 2,020 randomized; no significant target-vessel failure benefit; nonrobotic)

* **[NEJM 2026]** IVUS-Guided versus Angiography-Guided PCI in Unprotected Left Main Coronary Disease, [website](https://doi.org/10.1056/NEJMoa2600440) (OPTIMAL RCT; no significant primary composite outcome benefit; nonrobotic)

* **[J. Endovasc. Ther. 2026]** Early Experience of Fiber Optic RealShape Technology in Endovascular Interventions for Peripheral Artery Disease: A Prospective Single-Center Study, [website](https://doi.org/10.1177/15266028261489173) (prospective single-center study; online ahead of print)

* **[Int. J. Cardiol. 2026]** Intravascular imaging guidance in complex PCI: a meta-analysis of randomized trials across complex lesion subsets, [website](https://doi.org/10.1016/j.ijcard.2026.134971) (15 RCTs, 11,557 patients; pooled lower target-vessel failure; lesion subgroup results exploratory; nonrobotic)

<section id="Contributors"></section>



<section id="cite"></section>

# 👍 Citation - 引用

If you find this repository helpful, please consider citing:

```bibtex
@article{yao2026advancing,
  author  = {Yao, Tianliang and Lu, Bo and Kowarschik, Markus and Yuan, Yixuan and Zhao, Hubin and Ourselin, Sebastien and Althoefer, Kaspar and Ge, Junbo and Qi, Peng},
  title   = {Advancing Embodied Intelligence in Robotic-Assisted Endovascular Procedures: A Systematic Review of {AI} Solutions},
  journal = {IEEE Reviews in Biomedical Engineering},
  year    = {2026},
  volume  = {19},
  pages   = {248--266},
  doi     = {10.1109/RBME.2025.3641383}
}

@article{yao2026hierarchical,
  author  = {Yao, Tianliang and Liu, Dong and Liu, Tao and Lu, Bo and Yuan, Yixuan and Seneviratne, Lakmal and Althoefer, Kaspar and Dai, Jian S. and Qi, Peng},
  title   = {Hierarchical Learning Framework for Task-Level Autonomous Intraoperative Image-Guided Robotic Catheterization With In Vivo Validation},
  journal = {IEEE Transactions on Robotics},
  year    = {2026},
  volume  = {42},
  pages   = {4320--4339},
  doi     = {10.1109/TRO.2026.3747246}
}
```
