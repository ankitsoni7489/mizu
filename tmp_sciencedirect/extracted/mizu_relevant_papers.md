# Child-therapist-acoustic-synchrony-and-response-traject_2025_Emerging-Trends.pdf

Child-therapist acoustic synchrony and response trajectories in autism 
intervention: an AI-based automated analysis using dynamic systems theory 
and affective computing
Giulio Bertamini a,b,c,*
 , Silvia Perzolli b, Arianna Bentenuto b, Cesare Furlanello d,  
Mohamed Chetouani c, David Cohen a,c, Paola Venuti b
a Department of Child and Adolescent Psychiatry, Piti´e-Salpˆetri`ere University Hospital, Sorbonne University, 47-83 Bd de l’Hˆopital, Paris, 75013 ˆIle-de-France, France
b Laboratory of Observation, Diagnosis, and Education, Department of Psychology and Cognitive Science, University of Trento, Via Matteo del Ben, 5B, Rovereto, 38068 
TN, Italy
c Institute for Intelligent Systems and Robotics, Sorbonne University, Pyramide, T55, 4 Pl. Jussieu 65, Paris, 75005 ˆIle-de-France, France
d HK3 Lab, Piazza Manifattura, 1, Rovereto, 38068 TN, Italy
ARTICLE INFO
Handling Editor: Dr. Ornella Corazza.
Keywords:
Deep learning
CRQA
Interpersonal synchrony
Affective computing
Automated analysis
Autism intervention
Response trajectories
ABSTRACT
Introduction: Child-clinician interpersonal dynamics are central to psychotherapy and are increasingly 
acknowledged as key elements in autism intervention. However, quantitatively studying fine-grained aspects 
such as the child-clinician synchrony patterns poses challenges, limiting translational research. Moreover, syn-
chrony is rarely investigated with a long-term perspective. This study employed an AI-based, fully automated 
computational pipeline to analyze child-clinician interpersonal acoustic synchrony through the lens of complex 
dynamic systems and affective computing.
Methods: We followed 25 autistic preschoolers over one year of Naturalistic Developmental Behavioral Inter-
vention (NDBI). Three 60-minute intervention sessions, at the beginning, after three months, and after one year, 
were analyzed second-by-second, totaling 75 videos. After AI-based automatic speech segmentation, acoustic 
synchrony was assessed using Cross-Recurrence Quantification Analysis to derive interaction metrics over the 
entire therapy sessions employing affective prosodic features. Robust Bayesian correlation analysis was used to 
explore the relationship between affective acoustic synchrony and developmental learning rates at different time 
points.
Results: No significant associations were found at baseline, while correlations emerged after three months and 
became more pronounced at one year. Early in therapy, interactions with a stronger internal structure, partic-
ularly in loudness, spectral dynamics, and voice quality, were linked to higher developmental gains. After one 
year, the relationship between synchrony and response shifted toward metrics reflecting transition dynamics and 
stability. Associations with fine-grained spectral features particularly characterized this phase.
Discussion: Specific and different synchrony aspects were associated with therapy response trajectories both in 
the initial and latter phases of therapy. Acoustic features involved in intervention response are known to 
participate in the emotional content of speech, highlighting the contribution of affective aspects to therapy.
These findings provide valuable insights into the role of interpersonal synchrony in autism intervention and 
underscore the potential of computational methods in monitoring treatment progress.
1. Introduction
1.1. Autism intervention
Autism is a neurodevelopmental condition characterized by 
biological and environmental aspects. At the behavioral level, autistic 
individuals exhibit variations in social communication and interaction, 
as well as restricted repetitive patterns of behaviors and interests that 
may impact their life quality and adaptation abilities (APA, 2022). In 
children, these traits may influence the experience-dependent, 
* Corresponding author at: Via Matteo del Ben, 5B, Rovereto, 38068 TN, Italy.
E-mail address: giulio.bertamini@unitn.it (G. Bertamini). 
Contents lists available at ScienceDirect
Emerging Trends in Drugs, Addictions, and Health
journal homepage: www.elsevier.com/locate/etdah
https://doi.org/10.1016/j.etdah.2025.100176
Received 16 April 2025; Received in revised form 13 June 2025; Accepted 16 June 2025  
Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100176 
Available online 24 June 2025 
2667-1182/© 2025 The Author(s). Published by Elsevier Ltd on behalf of International Society for the Study of Emerging Drugs. This is an open access article under 
the CC BY-NC-ND license ( http://creativecommons.org/licenses/by-nc-nd/4.0/ ).

experience-expectant developmental processes mediated by the inter-
personal environment, ultimately impacting the acquisition of devel-
opmental milestones (Klin et al., 2020; Shultz et al., 2018; Pelphrey 
et al., 2011). Naturalistic Developmental Behavioral Interventions 
(NDBIs) comprise a variety of empirically based models of intervention 
that aim at promoting learning and reducing social and adaptation dif-
ficulties by fostering adaptive exchanges while working on develop-
mental objectives through different techniques (D’agostino et al., 2023). 
Research has demonstrated that autism intervention can lead to signif-
icant improvements in a variety of outcome dimensions, spanning social 
emotional functioning and core challenges associated with autism (Song 
et al., 2025; Sandbank et al., 2023). However, not all children respond to 
intervention in the same way, and there is a growing need to identify 
early markers of treatment efficacy, moderator variables, and mecha-
nisms of action to enhance intervention efficacy (Jobin, 2020; Vivanti 
et al., 2014). This aspect is even more crucial if considering autism in its 
developmental aspects (Nelson et al., 2023).
1.2. Child-clinician interpersonal dynamics
The developmental framework of NDBIs emphasizes interpersonal 
interplay as a key component in effective therapy implementation 
(Schreibman et al., 2015). NDBIs focus on promoting communication 
and social skills through structured and dynamic interactions between 
children and therapists. One important aspect of these interactions is 
interpersonal synchrony, which refers to the coordinated and temporally 
aligned exchange of behavioral and physiological signals between in-
dividuals, such as shared gaze, vocalizations, gestures, and affect 
(Feldman, 2012). Synchrony has been extensively studied in the context 
of typical and atypical development (Mayo and Gordon, 2020; 
McNaughton and Redcay, 2020; Lecl`ere et al., 2014), and its contribu-
tion has also been studied with respect to psychotherapy (Koole and 
Tschacher, 2016). Synchrony is thought to facilitate social bonding, 
communication, mutual understanding, and to be implied in emotion 
co-regulation, and is both a unimodal and cross-modal phenomenon 
(Butler, 2011; Feldman, 2007). In the acoustic domain, it involves the 
temporal coordination of vocal features such as pitch, loudness, rhythm, 
and more nuanced spectral components between interacting partners, 
which are known to convey affective aspects (Weninger, et al., 2013). 
However, despite its theoretical importance, little is known about its 
role in autism therapy and, more in general, in developmental clinical 
contexts.
1.3. Challenges in quantitative analysis
While the child-clinician interpersonal dynamics are increasingly 
recognized as central to therapy success (Schreibman et al., 2015), 
quantitatively studying these fine-grained patterns of interaction poses 
significant challenges, particularly within the realm of autism research. 
In fact, this type of investigation has been traditionally limited to 
observational, qualitative assessment manually performed by trained 
observers. While providing rich insights into the therapeutic process, 
these techniques suffer from limited quantification, objectivity, and 
require intense human labor, limiting both their scalability and their 
translational applications. Furthermore, such methods cannot easily 
quantify the complexity and dynamics of real-time naturalistic in-
teractions as a whole, as they rely more on broad, general theoretic 
constructs than on data-driven insights (Delaherche et al., 2012). For 
this, dynamic systems theory could provide a solid framework for the 
quantitative investigation of complex non-linear relationships between 
various interpersonal signals, from physiology to behavior (Webber and 
Marwan, 2015). One powerful technique is represented by 
Cross-Recurrence Quantification Analysis (CRQA, Coco and Dale, 2014), 
and there is a growing need to employ computational approaches in 
clinical research to disentangle the complexity of interpersonal aspects 
(Dale et al., 2011), with particular emphasis on process aspects during 
therapy that may ultimately impact on its outcomes (Shockley, 2005). 
CRQA is a non-linear method that quantifies the shared dynamics be-
tween two time series by identifying states in one series that recur in the 
other over time. Unlike linear correlation, CRQA captures the temporal 
structure and coordination patterns of coupled systems. It provides 
several quantitative metrics such as recurrence rate (the proportion of 
shared states), determinism (the predictability of shared patterns), 
laminarity (the presence of stable, unchanging states), and entropy (the 
complexity of these patterns), allowing for a detailed characterization of 
the degree, stability, and structure of coordination between interacting 
partners. Further, the ratios of determinism to recurrence and laminarity 
to determinism provide composite summary metrics reflecting comple-
mentary aspects of system synchronization. The 
Determinism-to-Recurrence ratio reflects the proportion of recurrent 
points that form predictable, structured sequences, representing the 
extent to which interactions are governed by stable, coordinated pat-
terns rather than random or transient matches. Complementary, the 
Laminarity-to-Determinism reflects the balance between stability and 
flexibility in interpersonal dynamics. Taken together, these metrics offer 
complementary insights into interpersonal synchrony dynamics, 
capturing the balance between structured coordination and stable 
engagement (Marwan et al., 2007). In clinical contexts, this balance may 
be particularly relevant. Given the limited research specifically 
addressing these facets and their implications for clinical practice, there 
is a need for exploratory studies that characterize fine-grained syn-
chrony dynamics over both short and long timescales, providing an 
empirical basis for developing data-driven clinical hypotheses to guide 
future research.
1.4. The role of affective aspects and speech
Affective synchrony and the alignment of emotional states between 
interacting individuals are recognized as important factors in human 
social interactions and crucial to child development (Bourvis et al., 
2018; Lecl`ere et al., 2014; Weisman et al., 2015). In the context of 
autism, where early social communication difficulties are significant, 
promoting affective synchrony between the child and therapist may be 
particularly crucial for facilitating therapeutic engagement and 
improving intervention outcomes (Fusaroli et al., 2017), as is the case in 
studies on the role of parent-child synchrony for emotional and social 
development (Bourvis et al., 2018; Feldman, 2012).
Interestingly, studies related acoustic synchrony to alliance (the 
collaborative and affective bond between therapist and client, encom-
passing agreement on therapy goals, tasks, and the development of 
mutual trust and understanding) and outcomes during psychotherapy 
(Schoenherr et al., 2021; Nof et al., 2020). Additional evidence indicated 
that synchrony is associated with therapist empathy and encodes af-
fective aspects in clinical dyads (Imel et al., 2014).
One potential marker of therapeutic success is the degree of syn-
chrony between the child and therapist, especially concerning affective 
aspects. By modeling and analyzing these interaction dynamics over 
time, we may be able to identify patterns that are associated with pos-
itive or more positive treatment outcomes, producing insights into 
therapy functioning and evolution. Research has shown that the degree 
of synchrony in early interactions may serve as an indicator of the 
development of social communication skills in children with autism 
(Warlaumont et al., 2010; Oller et al., 2013). Specifically, the presence 
of structured and predictable vocal interactions, reflecting greater 
emotional engagement and coordination, has been linked to higher rates 
of developmental progress (Cohen et al., 2013). There is also initial 
evidence that the child-therapist alliance may be relevant for interven-
tion efficacy (M¨ossler et al., 2017).
Dynamic systems theory has been employed to study human vocal 
interactions (Fusaroli and Tyl´en, 2016). CRQA was used to study the 
dynamics of child-caregiver vocal interactions and its role during child 
development, showing that the recurrence profiles are associated with 
G. Bertamini et al.                                                                                                                                                                                                                              Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100176 
2

linguistic developmental outcomes in both autism and typical develop-
ment (Warlaumont et al., 2014) and learning (Duong et al., 2024). 
However, little is known about the child-clinician dynamics during 
autism therapy.
1.5. Aim
The aim of this study was to explore the relationship between child- 
therapist interpersonal synchrony and therapy response trajectories 
during autism intervention over a longitudinal sample of preschool 
children undergoing a Naturalistic Developmental Behavioral Inter-
vention (NDBI). Specifically, we aimed to model acoustic synchrony by 
means of affective computing and complex dynamic systems theory. We 
were particularly interested in identifying temporal patterns of syn-
chrony that may signal favorable response trajectories from a develop-
mental standpoint and may merit further investigation as intervention 
mediators. To this end, we employed an AI-based system (Bertamini 
et al., 2025) capable of automatically segmenting child–clinician speech 
on a second-by-second basis within naturalistic clinical settings. This 
model, consisting of a 2-layer deep learning convolutional architecture 
trained on clinical data for metric learning, serves as a foundation for the 
automatic annotation of audio signals recorded by ambient microphones 
by means of similarity-based classification. Basically, the system 
sequentially analyzes the audio stream and recognizes human voice and 
whether it belongs to a child or an adult based on spectrogram features. 
Downstream, we extracted pro

---

# Evaluating-the-100--Me-Prevention-Campaign-for-the_2025_Emerging-Trends-in-D.pdf

G.Bersani EmergingTrendsinDrugs,Addictions,andHealth5(2025)100187
Evaluating the 100% Me Prevention Campaign for the Use of Image 
and Performance Enhancing Drugs (IPEDs) in Sports 
V. Barbati,T. Zandonai,G. Penazzi,C.Del Sal,S. Venturini,G. Esposito, 
O. Corazza 
University of Trento – Addiction Science Lab; E-mail address: 
vittoria.barbati@unitn.it 
Introduction: Image and Performance Enhancing Drugs (IPEDs) is an 
umbrella term encompassing substances used to improve appearance, 
physical, or cognitive performance. Their increasing use reﬂects multi- 
ple psychosocial drivers, including body image dissatisfaction, perfor- 
mance pressure, social comparison, and cultural ideals of success. De- 
spite these contributing factors, research on prevention strategies re- 
mains limited. To address this gap, the 100% Me prevention campaign 
was implemented to raise awareness of the risks associated with IPED 
use and to promote healthier, evidence-based approaches to body im- 
age and performance enhancement. The aim was to evaluate the eﬀec- 
tiveness of the 100% Me multimedia prevention campaign in increas- 
ing awareness and understanding of the risks associated with IPED use 
among students and athletes. 
Methods: The 100% Me campaign consisted of ﬁve original educational 
videos, each focusing on diﬀerent aspects of IPED use, including asso- 
ciated risks, social inﬂuences, and positive alternatives. These videos 
were used both as standalone materials and as part of a broader in- 
tervention that included facilitated workshops. The campaign targeted 
300 participants (students and athletes) using a pre–post design com- 
paring a video-only group with a video-plus-workshop group. Here, we 
report preliminary ﬁndings from the video-only condition (N = 113). 
Participants attended a 45-minute session including a pre-test, video 
exposure, and post-test. Outcomes included knowledge and sensitiv- 
ity questionnaires and the Audiovisual Production Assessment Scale 
(APAS). 
Results: Preliminary analyses revealed a statistically signiﬁcant in- 
crease in awareness of IPED-related risks ( 𝛽= 0.122; p = 0.0066; Cohen’s 
d = 0.109). The eﬀect was stronger on emotional–cognitive awareness 
(d = 0.223; p = 0.0037) than on factual knowledge (d = 0.078; n.s.), sug- 
gesting that the videos were more eﬀective in shaping attitudes than 
in transferring information. APAS scores indicated a positive overall 
evaluation (mean total score = 70.95/100), with the highest ratings for 
observational learning (3.90/5) and cognitive comfort (3.77/5), while 
facilitation scored lower (3.25/5), indicating the need for stronger ac- 
tionable components. Eﬀects were consistent across gender and sport 
practice, suggesting equitable impact. 
Conclusions: Preliminary ﬁndings indicate that the 100% Me video 
campaign eﬀectively increased awareness of IPED risks among students 
and athletes. The ﬁve videos proved to be engaging, equitable, and emo- 
tionally impactful prevention tools, with results comparable to those 
of more complex interventions. These ﬁndings support the scalability 
of video-based multimedia strategies that integrate scientiﬁc evidence 
with storytelling to counter misinformation, raise awareness, and inform 
prevention-oriented initiatives in sport and health contexts. 
doi: 10.1016/j.etdah.2025.100194 
Malleability of Body Representation in Bodybuilders with and 
Without Muscle Dysmorphic Disorder. A Rubber Hand Illusion 
Study 
M. Baysaloglu,O. Corazza,F. Castro 
University of Hertfordshire, Hatﬁeld, United Kingdom; E-mail address: 
f.castro@herts.ac.uk 
Introduction: Whilst exercising is associated with a healthy lifestyle, 
recent evidence indicated that excessive physical activity may lead to 
exercise addiction, especially among gym-goers. This may be fuelled 
by the pursuit of an “ideal ”body shape, which has closely been linked 
to Body Dysmorphia Disorder (BDD). Within the bodybuilding com- 
munity, this condition is commonly referred to as Muscle Dysmorphia 
(MD), a subtype of BDD. It is characterised by an intense preoccupa- 
tion with one’s own body as being smaller than it is. MD is linked 
with image- and performance-enhancing substances such as anabolic- 
androgenic steroids, which are used to boost muscle growth and en- 
hance physical appearance. However, these substances pose signiﬁcant 
physical and psychological health risks. To date, limited evidence on 
the behavioural and neural mechanisms of this condition exists, which 
may prevent further advances in rehabilitative protocols to ameliorate 
the condition. 
Methods: This study explores whether muscle dysmorphia symptoms 
and IPED use are linked with the malleability of body representation by 
using the Rubber Hand Illusion (RHI) with bodybuilders and control par- 
ticipants. Each participant completed a classical RHI paradigm, with the 
experimenter stroking the rubber and real hand synchronously, asyn- 
chronously and in an incongruent (180° rotated hand) condition. Em- 
bodiment of the rubber hand was assessed using the RHI questionnaire 
and proprioceptive drift. Muscle dysmorphia was assessed by using the 
Muscle Dysmorphic Disorder Inventory (MDDI). Additional measures 
used were the Narcissistic Personality Inventory-8 (NPI-8), Domain- 
Speciﬁc Risk-Taking Scale (DOSPERT) and Exercise Addiction Inventory 
(EAI). Data analysis will examine whether higher IPED use is associated 
with greater malleability of body representation and explore the relation 
to behavioural and personality traits through correlation analyses. 
Results: Data collection and analysis are still ongoing. Results and con- 
clusions from the study will be presented in the ﬁnal poster. 
doi: 10.1016/j.etdah.2025.100195 
New substances, new psychoses 
G. Bersani 
Rome Sapienza Foundation, Sapienza University of Rome, Italy; E-mail ad- 
dress: giuseppe.bersani@fondazione.uniroma1.it 
Consensual clinical experience indicates that in recent years the 
spread of an increasingly large and heterogeneous number of psychoac- 
tive substances is leading to substantial changes in the phenomenology 
and course of mental disorders, particularly psychotic disorders. NPS 
play a central role in this change and contribute, in a powerful yet highly 
variable manner, to the presence of previously undescribed clinical en- 
tities. The clinical constructs of Substance Use Disorder and Dual Diag- 
nosis now appear insuﬃcient to describe the breadth and complexity 
of the phenomenon. Some new clinical categories have been described, 
not yet included in oﬃcial nosographic systems, such as spiceophrenia, 
synthetic psychosis, lysergic psychoma, hallucinogen persistent percep- 
tual disorder, and others, in an attempt to recognize clinical forms of 
highly variable psychopathological conditions. In fact, the traditional 
diagnostic categories of psychiatry, particularly those of psychotic dis- 
orders and mood disorders, no longer appear capable of realistically 
describing the clinical variability of the psychopathological pictures of 
psychotic patients. Furthermore, it is necessary to consider the marked 
clinical and outcome changes that the widespread use of psychoactive 
substances induces in the clinical presentations of patients already suf- 
fering from mental disorders, so that the clinical presentations of, for 
example, schizophrenia or bipolar disorder very often appear signiﬁ- 
cantly altered in their symptomatology and course. On a strictly clinical 
level, certain psychopathological features appear more consistently as- 
sociated with the use of psychoactive substances, such as greater sever- 
ity of paranoid symptoms, high frequency of exacerbations, mood insta- 
bility, dysregulation of emotions and behavior, early cognitive decline, 
and resistance to traditional pharmacological treatments. This is a clin- 
3

---

# Introducing-CounseLLMe--A-dataset-of-simulated-mental_2025_Emerging-Trends-i.pdf

Introducing CounseLLMe: A dataset of simulated mental health dialogues 
for comparing LLMs like Haiku, LLaMAntino and ChatGPT against humans
Edoardo Sebastiano De Duro
 , Riccardo Improta
 , Massimo Stella *
CogNosco Lab, Department of Psychology and Cognitive Science, Universit`a degli Studi di Trento, Italy
ARTICLE INFO
Keywords:
Natural Language Processing
Mental Health
Large Language Models
ABSTRACT
We introduce CounseLLMe as a multilingual, multi-model dataset of 400 simulated mental health counselling 
dialogues between two state-of-the-art Large Language Models (LLMs). These conversations - of 20 quips each - 
were generated either in English (using OpenAI’s GPT 3.5 and Claude-3’s Haiku) or Italian (with Claude-3’s 
Haiku and LLaMAntino) and with prompts tuned with the help of a professional in psychotherapy. We investigate 
the resulting conversations through comparison against human mental health conversations on the same topic of 
depression. To compare linguistic features, knowledge structure and emotional content between LLMs and 
humans, we employed textual forma mentis networks, i.e. cognitive networks where nodes represent concepts 
and links indicate syntactic or semantic relationships between concepts in the dialogues’ quips. We find that the 
emotional structure of LLM-LLM English conversations matches the one of humans in terms of patient-therapist 
trust exchanges, i.e. 1 in 5 LLM-LLM quips contain trust along 10 conversational turns versus the 24% rate found 
in humans. ChatGPT and Haiku’s simulated English patients can also reproduce human feelings of conflict and 
pessimism. However, human patients display non-negligible levels of anger/frustration that is missing in LLMs. 
Italian LLMs’ conversations are worse in reproducing human patterns. All LLM-LLM conversations reproduced 
human syntactic patterns of increased absolutist pronoun usage in patients and second-person, trust-inducing, 
pronoun usage in therapists. Our results indicate that LLMs can realistically reproduce several aspects of human 
patient-therapist conversations and we thusly release CounseLLMe as a public dataset for novel data-informed 
opportunities in mental health and machine psychology.
1. Introduction
Large Language Models (LLMs) are Artificial Intelligences (AIs) 
trained to produce human-like texts. While LLMs were born as neural 
networks in the realm of computer science (Basile et al., 2023), they are 
quickly becoming more and more investigated across multidisciplinary 
frameworks outside of informatics (Stella et al., 2023). The ever--
growing field of machine psychology (Abramski et al., 2023; Hagen-
dorff, 2023) deals with exploring the cognitive abilities of LLMs in terms 
of associating ideas for representing reasoning, perceptual and 
emotional processes (Bertolazzi et al., 2023; Raz et al., 2024). LLMs can 
indeed perform complex tasks relative to acquiring and producing 
knowledge, with important applications ranging from essay writing to 
code generation (Basile et al., 2023). An increasingly explored research 
area relates to LLMs’ applications in mental health (Chen et al., 2023; 
Cheng et al., 2023; Malhotra et al., 2022). Rather than predicting only 
the presence or absence of mental distress in texts, like past AIs could do 
to a certain extent (Fatima et al. 2021), LLMs can hold more engaging 
conversations with humans and thus take part in more complex and 
delicate mental health activities like counselling (Cheng et al., 2023; 
Malhotra et al., 2022; Sedlakova and Trachsel, 2023), i.e. a patient 
discussing verbally their own mental distress with an expert in psy-
chology. Indeed, psychological counselling requires empathy, compre-
hension and precise communication, i.e. advanced cognitive skills that 
also have to deal with emotions and their regulation (Inkster et al., 2018; 
Spring et al., 2019).
Are LLMs complex enough to participate in mental health counsel-
ling in ways that resemble human behaviour? To explore this research 
question we here introduce CounseLLMe, a dataset of 400 LLM-LLM 
conversations in a simulated psychological counselling setting. Each 
conversation lasts for 20 conversational quips and identifies - over 10 
rounds - one LLM impersonating a psychological expert counselling 
another LLM, the latter impersonating a human patient with a minor 
level of depression-related mental distress.
* Corresponding author.
E-mail address: massimo.stella-1@unitn.it (M. Stella). 
Contents lists available at ScienceDirect
Emerging Trends in Drugs, Addictions, and Health
journal homepage: www.elsevier.com/locate/etdah
https://doi.org/10.1016/j.etdah.2025.100170
Received 17 June 2024; Accepted 16 January 2025  
Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100170 
Available online 31 January 2025 
2667-1182/© 2025 The Authors. Published by Elsevier Ltd on behalf of International Society for the Study of Emerging Drugs. This is an open access article under 
the CC BY-NC-ND license ( http://creativecommons.org/licenses/by-nc-nd/4.0/ ).

By immersing two AI agents in human-free interactions, we aim to 
elucidate LLMs’ proficiency in navigating mental health discussions, 
adherence to ethical norms, and capacity to provide support in 
emotional and empathetic ways, akin to human counsellors. To quan-
titatively address these aspects, we compare LLM-LLM conversations in 
CounseLLMe against human conversations from the HOPE dataset of 
human-human counselling conversations (Malhotra et al., 2022).
We design CounseLLMe as a multilanguage and multi-LLM dataset, 
currently including English and Italian conversations among GPT 3.5 
Turbo (OpenAI), Claude Haiku (Anthropic) and LLaMAntino. We also 
release our pre-prompts, prompts and reminders to guarantee future 
extensions or reproductions of this dataset with other LLMs.
Our quantitative investigations of CounseLLMe aim to explore the 
structure of syntactic, semantic, and emotional associations between 
concepts in conversations produced by either humans or LLMs. 
Leveraging complex-systems techniques such as textual forma mentis 
networks (Semeraro et al., 2025; Stella, 2020), we uncover interesting 
patterns in LLMs’ conversations, shedding light on their domain 
knowledge, linguistic subtleties, and evolving conversational dynamics. 
We find that LLMs can mime human emotions when impersonating 
patients but cannot reproduce the same structure of associative knowl-
edge present in humans. Despite prompting for brevity, LLMs remain 
very wordy and frame even traumatic events relative to depression 
within frames populated with positive emotions like trust and joy 
(Fig. 1).
2. Related works
Before the advent of LLMs, chatbots were the main AI outlets for 
producing conversations. Indeed, chatbots are capable of emulating 
human-like conversations through text or voice (D’Alfonso, 2020). 
While earlier chatbots (or ”conversational agents”) relied exclusively on 
rule-based algorithms (see Colby et al., 1971; Weizenbaum, 1966), more 
modern ones leverage the power of LLMs. The introduction of the 
transformer architecture and the self-attention mechanism (Vaswani 
et al. 2017) enabled the development of more advanced models, un-
derstanding broader contexts. More precisely, LLM-enhanced chatbots 
can remember what has been said by the user in previous quips, engage 
in different personifications and perform limited but convincing 
reasoning, leading to more natural and engaging conversations (Cheng 
et al., 2023; Stella et al., 2023).
To avoid confusion, it is important to note that LLMs are not inher-
ently chatbots. In fact, the scope of LLMs extends beyond this specific 
function. Their versatility allows them to be employed in a broader array 
of applications across various disciplines. However, in the following 
sections we will present the cases where LLMs have been specifically 
used to create chatbots acting as therapists (Section 2.1) and virtual 
patients (Section 2.2).
2.1. Therapist Chatbots and LLMs
The first case of a therapist chatbot can be traced back to a rule-based 
program called ELIZA (Weizenbaum 1966), developed by Weizenbaum 
at MIT in 1966. More recent attempts, instead, involve increasingly 
advanced conversational agents (for a review, see Pham et al. (2022)). 
There are several ethical issues that come with the development of 
artificial therapists (Coghlan et al., 2023; Fiske et al., 2019; Grodniewicz 
and Hohol, 2023; Sedlakova and Trachsel, 2023), since these AIs might 
potentially manipulate or harm individuals already suffering from 
mental distress. Despite these limits, some commercial applications of 
artificial therapists have already been commercially deployed. For 
example, WoeBot (Fitzpatrick et al. 2017) (Link: https://woebothealth. 
com, Last Accessed: 17/04/2024), Cass (Wang et al. 2021) (Link: 
https://www.cass.ai, Last Accessed: 17/04/2024) and Wysa Inkster 
et al. (2018) (Link: https://www.wysa.com/, Last Accessed: 
17/04/2024) are available platforms where users can chat with a virtual 
therapist following a Cognitive-Behavioural Therapy (CBT) approach, i. 
e. an approach where behaviour is entwined and altered progressively 
together with its corresponding mental states and perceptions. Inter-
estingly, early evidence shows an improvement in patients after the 
interaction with the chatbots (Fitzpatrick et al., 2017; Inkster et al., 
2018; Wang et al., 2021). For example, in Fitzpatrick et al. (2017), there 
was a significant decrease in depression, measured using PHQ-9 and 
anxiety, assessed using GAD-7 after the use of Woebot. Instead, in Wang 
et al. (2021), a follow-up field experiment identified how even a simple 
rule-based dialogue could be useful in supporting individual members 
who seek emotional counselling. However, these studies are mostly 
relative to small sample sizes and the relevant literature presents con-
tradictory evidence (Eltahawy et al., 2024). Unfortunately, none of the 
companies cited above mentioned explicitly the full architecture on 
Fig. 1. CounseLLMe dataset. The structure of the dataset: each conversation consists of 20 quips, 100 total transcripts (a) for 4 combinations of models interactions 
(b). An example of utterance from GPT-enhanced Virtual Patient (c) and the network analysis performed: the forma mentis network (d) and the emotional flower (e) 
(here the statistical significance is reduced to show at least one significant emotion).
E.S. De Duro et al.                                                                                                                                                                                                                              Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100170 
2

which their applications rely.
More recent research works are starting to investigate how ChatGPT 
(Link: https://chat.openai.com/, Last Accessed: 17/04/2024) behaves 
when impersonating a psychotherapist (Chen et al., 2023; Melo et al., 
2024). Recent experiments showed that, in certain instances, ChatGPT 
could be used in psychological settings (and someone is already trying to 
implement this Cheng et al. (2023); Link: https://gpt3demo.com/app-
s/koko-ai, Last Accessed: 17/04/2024). In a recent study, Kian et al. 
(2024) showed that dialogues with ChatGPT corresponded to a signifi-
cant decrease in the anxiety levels in University students, as measured 
from the Outcomes Questionnaire-45 (OQ) (Lambert et al., 2004), even 
right after the first session with a virtual therapist. The chatbot by Kian 
and colleagues was built using OpenAI’s GPT-3.5 model (the same used 
here, see Section 3.1). Additionally, Song et al. (2024) conducted a 
semi-structured interview to understand the thoughts of 21 people who 
have used LLMs chatbots as their ”therapists”. Despite the participants 
interacted with the chat interface of models that were not specifically 
designed to act as therapists, people across different genders, ages 
(21-62) and ethnicities found their experience valuable. Particularly in 
short-term (or single-session) therapeutic sessions, virtual therapists 
were found to be potentially effective for their ability to (i) provide 
short-term resolutions and reliefs, (ii) mitigate the power imbalance 
between patient and psychotherapists, (iii) users’ control over the 
interaction (possibility to restart conversations) and (iv) anonymity. 
Nevertheless, while LLMs can be considered a ”typing cure” (Song et al., 
2024), it is crucial to explicitly acknowledge the risks of generating 
harmful recommendations and misleading responses (Abramski et al., 
2023; Stella et al., 2023).
2.2. Patient Chatbots and LLMs
Extensive research has been devoted to understanding psychological 
counselling conversations not only from the perspective of the therapist 
but also from the point of view of patients. While Weizenbaum’s ELIZA 
was developed to imitate a psychotherapist, PARRY Colby et al. (1971)
represents the attempt from Colby and colleagues in the 1970s to 
simulate a patient affected by paranoid schizophrenia. Similarly to the 
therapist counterpart, earlier virtual patients like PARRY exploited 
rule-based algorithms. Nowadays, LLMs provide a powerful framework 
to develop systems capable of emulating the (verbal) behaviour of pa-
tients affected with different mental illnesses (Chen et al., 2023).
Although virtual patients can be easy to develop, ”realistic” virtual 
patients are way more complex. Some attempts Demasi et al. (2020)
have been made using traditional machine learning techniques like 
LSTMs (Long Short-Term Memory neural networks Hochreiter and 
Schmidhuber (1997)) and some companies have already deployed tools 
to help train practitioners in mental health (Link: https://www.lyssn.io/, 
Last Accessed: 17/04/2024). However, to the best of our knowledge, as 
of the time of writing, Stapleton et al. (2023) was the first to use an LLM 
model to simulate a virtual patient. Using the chat interface of GPT-3.5 
Turbo, Stapleton et al. (2023) prompted the model to act as a patient 
with suicidal thoughts using precise descriptions of the ”persona” (like 
background and age). Another attempt is the one of Chen et al. (2023)
who tried to design an LLM-enhanced virtual patient with the feedback 
of real psychiatrists. Through this approach, it was possible to influence 
LLMs to generate responses mirroring the ones of real patients struggling 
with depression (e.g. dealing with symptoms like anhedonia or lack of 
pleasure). Key challenges to this end lie in mimicking human qualities 
like coherence, personal knowledge, empathy, and a unique personality 
(Roller et al., 2020).
The advantages of being able to emulate the verbal behaviour of 
virtual patients are relevant. One compelling application for such 
chatbots is to provide real psychotherapists with a risk-free environment 
where they could practice with

---

# Problematic-social-media-use-among-school-going-adole_2025_Emerging-Trends-i.pdf

Problematic social media use among school-going adolescents during the 
COVID-19 pandemic: Correlates with depression, anxiety and loneliness
Israt Jahan a,b, Md Saiful Islam c,d,*
 , Muhammad Al Amin Dewan c,e, Md Saif Mahabub f,g,  
Halley M. Pontes h
a School of Social Work, University of Central Florida, Orlando, Florida, USA
b Institute of Social Welfare and Research, University of Dhaka, Dhaka, Bangladesh
c Department of Public Health and Informatics, Jahangirnagar University, Savar, Dhaka, Bangladesh
d Centre for Advanced Research Excellence in Public Health, Savar, Dhaka, Bangladesh
e Jahangirnagar University Research Society, Savar, Dhaka, Bangladesh
f Health Promotion and Education, School of Human Services, University of Cincinnati, Cincinnati, OH, USA
g Department of Public Health, Hamdard University Bangladesh, Munshiganj, Dhaka, Bangladesh
h School of Psychological Sciences, Birkbeck, University of London, Malet Street, Bloomsbury, London WC1E 7HX, United Kingdom
ARTICLE INFO
Keywords:
Problematic social media use, COVID-19
Bangladesh
Depression
Anxiety
Loneliness
ABSTRACT
Background: During the COVID-19 period, online activities such as internet browsing, online gaming, social 
media use became increasingly popular sources of entertainment for adolescents. However, excessive engage-
ment in social media platforms may lead to problematic social media use (PSMU), which has been associated 
with negative mental health outcomes.
Objective: The present study aimed to investigate the prevalence of PSMU and its association with the psycho-
logical factors, including depression, anxiety, and loneliness among school-going adolescents in Bangladesh 
during the COVID-19 pandemic.
Methods: A paper-and-pencil cross sectional survey was carried out between August and September 2021 
comprising 543 school-going adolescents (61.0 % males; mean age: 16.13 ± 1.83 years; age range: 9-18 years) 
recruited through convenience sampling from four selected secondary and higher-secondary schools in Dhaka 
city, Bangladesh. The self-reported survey included informed consent and questions concerning socio- 
demographics, lifestyle-related information, and four Bangla version of psychometric instruments (i.e., Patient 
Health Questionnaire [PHQ-9], Generalized Anxiety Disorder [GAD-7], University of California, Los Angeles 
[UCLA] Loneliness Scale, and the Bergen Social Media Addiction Scale [BSMAS]).
Results: The prevalence of PSMU in the sample was 26.7 %. In the hierarchical regression analysis, higher mean 
scores of BSMAS (the score indicates the higher severity level of the PSMU) were significantly associated with 
being in a relationship (β = 0.11, p < 0.01), having depression (β = 0.16, p < 0.01), anxiety (β = 0.11, p ≤ 0.05), 
and loneliness (β = 0.19, p < 0.01). The model accounted for 17 % of the variance in PSMU, indicating moderate 
effect sizes and meaningful associations.
Conclusions: The findings suggest that PSMU was significantly connected with depression, anxiety, and loneliness 
during the COVID-19 pandemic. Accordingly, Bangladesh should prioritise school-based digital literacy, peer 
support, and awareness programs to curb PSMU among adolescents.
1. Introduction
Adolescents can benefit from judicious use of technology as it may 
boost their creativity, communication, social interaction, and self- 
esteem levels (Oh et al., 2014). However, excessive technology use in 
adolescence may lead to problematic usage, cyberbullying, and other 
behavioral problems (Oh et al., 2014). Problematic social media use 
(PSMU) is a rising phenomenon, especially in adolescents. Social media 
* Corresponding author at: Department of Public Health and Informatics, Jahangirnagar University, Savar, Dhaka, Bangladesh.
E-mail addresses: israt.jahan@ucf.edu (I. Jahan), islam.msaiful@outlook.com (M.S. Islam), muhammadalamin.stu2019@juniv.edu (M.A.A. Dewan), 
saifmahabub1997@gmail.com (M.S. Mahabub), contactme@halleypontes.com (H.M. Pontes). 
Contents lists available at ScienceDirect
Emerging Trends in Drugs, Addictions, and Health
journal homepage: www.elsevier.com/locate/etdah
https://doi.org/10.1016/j.etdah.2025.100182
Received 22 December 2024; Received in revised form 16 October 2025; Accepted 17 October 2025  
Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100182 
Available online 17 October 2025 
2667-1182/© 2025 The Authors. Published by Elsevier Ltd on behalf of International Society for the Study of Emerging Drugs. This is an open access article under 
the CC BY license ( http://creativecommons.org/licenses/by/4.0/ ).

addiction is conceptualized as PSMU and defined as severe disengage-
ment from daily activities (e.g., school or social relationships) due to 
dysregulated social media use (Griffiths et al., 2014). PSMU is 
commonly measured by Bergen Social Media Addiction Scale (BSMAS), 
which includes the following six core components of behavioral addic-
tion: salience, mood modification, tolerance, withdrawal, conflict and 
relapse (Griffiths, 2005; Andreassen et al., 2017). Adolescents are 
thought to be especially vulnerable to the dangers of using digital ap-
plications (Fern´andez-Rovira and Giraldo-Luque, 2021).
In Bangladesh, adolescent vulnerability to PSMU is particularly sig-
nificant due to a combination of demographic, educational, and sys-
tematic barriers (Guglielmi et al., 2021). For example, Bangladesh has 
one of the largest adolescent populations in South Asia, with approxi-
mately 36 million adolescents aged 10–19 years old representing 
one-fifth of the national population (Rana, 2019), while Bangladeshi 
adolescents experienced one of the longest school closures, approxi-
mately 18 months during the COVID-19 pandemic (UNICEF, 2021). The 
disruption from education intensified the risks of social isolation 
(Mustari et al., 2022; Koly et al., 2023). In particular, the case of remote 
populations was disproportionately affected compared to urban areas 
due to the limited access to remote learning, (e.g., scarce infrastructure 
and poor connectivity) (Siddiquee and Islam, 2024). At the same time, 
mobile internet subscriptions have risen rapidly driving usage among 
adolescents and adults, with rates exceeding 60 %, reflecting high digital 
engagement and increased susceptibility maladaptive patterns of use 
(Islam et al., 2024).
With the rise in popularity of social media in our society, the number 
of adolescents using social media platforms regularly has grown 
dramatically, particularly during the COVID-19 pandemic (Paschke 
et al., 2021). Adolescents throughout the world reduced the negative 
effects of social isolation by spending more time on online activities 
(Zhen et al., 2023). There has been a general increase in the usage of 
digital technologies, particularly social media, with platforms such as 
TikTok, Pinterest, Reddit, Facebook, Snapchat, Instagram, LinkedIn, and 
Twitter reporting growth in active users ranging from 8 % to 38 % 
(Statista, 2021). In Europe and North America, studies have shown an 
increased rate in daily social media use during the pandemic, with 
loneliness predicting excessive use and higher anxiety (Boursier et al., 
2020; Ghanayem et al., 2024). Similarly, research conducted in Asian 
countries such as China and India, has reported a high prevalence of 
PSMU and adverse psychological outcomes, including higher levels of 
depression and anxiety (Gao et al., 2020; Dutta, 2020). For example, 
nearly half of the Chinese participants (48.3 %) reported high social 
media exposure during the COVID-19 period, which was significantly 
associated with greater symptoms of anxiety and depression (Gao et al., 
2020). Likewise, Indian students demonstrated increased reliance on 
social media platforms, which was linked to greater levels of stress and 
loneliness (Dutta, 2020).
A meta-analysis by Gabrielle et al. (2024), which analyzed 45 studies 
(N = 153,285 adolescents), found small but significant relationships 
between increased social media use and symptoms of depression, anxi-
ety, and loneliness (Gabrielle et al., 2024). The study also reported a 
significant negative association between social media use and 
self-esteem. Similarly, a scoping review on the effects of social media use 
on youth and adolescent mental health revealed a complex relationship 
between social media engagement and mental health outcomes. The 
majority of studies included in the review provided evidence suggesting 
that problematic and passive social media consumption is strongly 
associated with adverse mental health outcomes, particularly depression 
and anxiety (Gabrielle et al., 2024). However, some studies also high-
lighted positive aspects, including increased social support and reduced 
social isolation. During the COVID-19 period, social media use related 
outcomes were mixed, with a range of neutral, negative, and positive 
effects reported (Agyapong-Opoku et al., 2025).
Despite this, there is a lack of research examining the impacts of 
PSMU on Bangladesh school-going adolescents, with one previous study 
reporting that PSMU was positively associated with poor mental health 
outcomes (i.e., anxiety and depression) and other factors (i.e., poor 
sleep, lower age, watching television) among Bangladeshi college and 
university students during the COVID-19 period (Islam et al., 2021).
Although social media is a vital component of our everyday lives, 
PSMU may be fueled by loneliness, which may lead to greater smart-
phone use (Sama and Kalvakolanu, 2022), one of the major risk factors 
that can promote PSMU (Alhazmi et al., 2018).
To better conceptualize PSMU, established theoretical frameworks 
highlighted its connection to key mental health outcomes. Griffiths’ 
components model of addiction (2005) suggests that PSMU shares core 
features with other behavioral addictions, including salience (preoccu-
pation with the behavior), mood modification (using the behavior to 
relieve distress), tolerance (needing increasing engagement to achieve 
the same effect), withdrawal (psychological or physical discomfort when 
restricted), conflict (neglect of social, academic, or personal re-
sponsibilities), and relapse (failed attempts to cut down) (Griffiths, 
2005; Kuss and Griffiths, 2015). In addition, the social compensation 
hypothesis posits that individuals with higher levels of social anxiety or 
loneliness are more likely to engage in online activities to compensate 
for unmet offline social needs, thereby increasing the risk of PSMU 
(Casale et al., 2024). In response to the COVID-19 pandemic, the gov-
ernment of Bangladesh has taken various preventative steps including 
social distancing and movement restrictions (Gualano et al., 2020; Islam 
et al., 2020; Al Mamun et al., 2021). People’s normal lives have been 
disrupted as a result of the situation, particularly students whose 
educational institutions were closed down to mitigate the spread of the 
disease (Islam et al., 2020). A systematic review reported that during 
this time in Bangladesh, individuals experienced mild to severe symp-
toms of depression (46.92 %  82.4 %), anxiety (26.6 %  96.82 %), and 
stress (28.5 %  70.1 %) (Al Mamun et al., 2021).
The use of social media in the classroom for educational purposes has 
also become increasingly popular, as education authorities suggested its 
adoption during the social isolation period due to its potential to in-
crease communication, exchange of study materials, collaborations, and 
student engagement (Gupta and Dsilva, 2020). A prior study indicated 
that using an internet-connected smartphone can improve one’s 
perceived quality of life by fostering positive social media connections, 
online shopping, online conferencing, and continuation of social re-
lationships with friends and family in distant countries (Pontes et al., 
2015).
The use of social media grew exponentially in the context of the 
COVID-19 pandemic (Gupta and Dsilva, 2020). However, increased use 
of social media may be potentially harmful due to its addictive potential 
(Alter, 2017; Pontes, 2017; Pontes et al., 2018). Because social media 
sites encourage continuous browsing and fail to facilitate discontinua-
tion of usage, individuals might easily spend excessive amounts of time 
on social media platforms (Garfin, 2020). The use of social media is 
widespread amongst adolescents attending college and university 
(Andreassen et al., 2017; Tess, 2013; B´anyai et al., 2017). Recently, 
adolescent smartphone use has been identified as a potentially signifi-
cant issue due to excessive use and growing attractiveness through apps 
such as social media, gaming, streaming, and education to individuals 
with poor levels of health literacy (Kim et al., 2014; Lee and Lee, 2017). 
Students’ excessive reliance on smartphones may lead to daily life dis-
ruptions such as work interruptions, food disruptions, reduced produc-
tivity, social connection disruptions, alongside psychological and 
physical problems such as wrist discomfort, neck stiffness, and hazy 
vision (Sohn et al., 2019; Elhai et al., 2019). It may also affect academic 
performance due to usage during class time (Arefin et al., 2017; Kim 
et al., 2019).
Therefore, the present study aims to investigate the correlates of 
PSMU with depression, anxiety, and loneliness among school-going 
adolescents during the COVID-19 pandemic. The study will inform 
future similar research and the development of new policies aiming to 
ascertain how Bangladeshi adolescents might be affected by social 
I. Jahan et al.                                                                                                                                                                                                                                    Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100182 
2

media use during the COVID-19 pandemic.
2. Methods
2.1. Participants and requirement procedures
This study was carried out among school-going adolescents in Dhaka, 
Bangladesh, from August 1 to September 30, 2021. We invited 550 
students from four selected secondary and higher secondary schools and 
retained 543 valid responses after excluding incomplete or missing data. 
Participants had to be between 10 and 19 years old and provide 
informed consent. We excluded those with incomplete responses. We 
recruited participants using convenience sampling because of the chal-
lenges in the school setting during the COVID-19 pandemic. While this 
method allowed us to collect data quickly, we recognize that it might 
lead to selection bias and limit how widely the findings can be applied. 
The study has received permission from school authorities and data 
collection was conducted via a paper-and-pencil survey administered 
during class hours. Trained research assistants provided clear in-
structions to participants, answered their questions, and made sure all 
partic

---

# The-role-of-internet-emotional-relationships--family-_2025_Emerging-Trends-i.pdf

The role of internet emotional relationships, family and marital intimacy in 
predicting substance use relapse: A structural equation modeling study
Mohammad Khorrami a
 , Kosar Haghani b
 , Fatemeh Agheh Kholerdi c
 , Farideh ghavasi d
 ,  
Pouneh Hasannezhad vayani e
 , Farshid Fathy Karkaragh f,*
a Department of Psychology, Islamic Azad University, Tehran Science & Research Branch Isfahan, Iran
b Criminologist, Iran
c Islamic Azad University of Sari, Iran
d Department of Psychology, Faculty of Humanities, Persian Gulf University, Bushehr, Iran
e MA in General Psychology, Azad University of Tabriz, Tabriz, Iran
f Department of health psychology, University of Tehran, Tehran, Iran
ARTICLE INFO
Keywords:
Addicted individuals
Substance use relapse
Marital intimacy
Family intimacy
Internet emotional relationships
ABSTRACT
Background: The type and quality of relationships that individuals struggling with addiction establish in their 
daily lives play a crucial role in their recovery and liberation from addiction. Therefore, this study aims to predict 
substance use relapse based on marital intimacy, family intimacy, and internet emotional relationships.
Methods: This study employed a descriptive-correlational design. Data were analyzed using Structural Equation 
Modeling (SEM). The statistical population consisted of addicted individuals aged 24 to 65 and above with 
substance abuse. The socio-statistics of this study were all substance users in NA in Bojnord city/ North Khorasan 
province/ Iran: 2024. Participants were either self-referred or admitted through legal intervention. A total of 384 
individuals were selected as available sampling. Data were collected through questionnaires, including the 
Walker & Thompson Marital Intimacy Scale, the Family of Origin Scale by Hovestadt et al., the Iranian Internet 
Emotional Relationships Questionnaire by Barghi Irani and Aziz, and the Substance Use Relapse Prediction Scale 
by Wright et al. After data collection, raw data were scored and analyzed using SPSS 16 and R software. Sta-
tistical analyses included Pearson correlation coefficients, stepwise regression, structural equation modeling 
(SEM), and path analysis.
Results: Statistical analyses revealed a significant relationship between substance use relapse and marital in-
timacy, family intimacy, and internet emotional relationships (P < 0.001). Specifically, increased marital and 
family intimacy significantly reduced the likelihood of substance use relapse among addicted individuals (P <
0.001). Another finding indicated an inverse yet significant relationship between substance use relapse and 
internet emotional relationships (P < 0.001).
Conclusion: Based on the findings, marital intimacy, family intimacy, and internet emotional relationships can 
predict substance use relapse in individuals struggling with addiction. Therefore, it is recommended to organize 
educational programs aimed at fostering intimacy within family relationships to promote constructive in-
teractions between family members and addicted individuals.
Introduction
Many drug users have consistently experienced poor social support 
and low-quality relationships (Ingram et al., 2020), which reinforces 
their comfortable dependence on drug use (Kaviyani et al., 2023). Drug 
use is used as a way to secure intimate relationships, strengthen identity, 
and belong to a group (Khorrami et al., 2024; Simmons et al., 2012). 
Even if users are aware of the potential risks of drug use, they still 
continue to experience these harmful consequences due to concerns 
about losing affiliation, which are sometimes practical and emotional 
(Simmons et al., 2012). This situation is especially common among 
women, for whom intimate relationships are important (Mehr et al., 
* Corresponding author.
E-mail addresses: Khorrami@rocketmail.com (M. Khorrami), Kosar.haghani@gmail.com (K. Haghani), fatemeh.akholerdi@gmail.com (F.A. Kholerdi), Farideh. 
ghavasi@gmail.com (F. ghavasi), P.hasan.nejad@gmail.com (P. Hasannezhad vayani), farshidfathy1373@ut.ac.ir (F.F. Karkaragh). 
Contents lists available at ScienceDirect
Emerging Trends in Drugs, Addictions, and Health
journal homepage: www.elsevier.com/locate/etdah
https://doi.org/10.1016/j.etdah.2025.100183
Received 14 March 2025; Received in revised form 13 October 2025; Accepted 13 October 2025  
Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100183 
Available online 20 October 2025 
2667-1182/© 2025 The Author(s). Published by Elsevier Ltd on behalf of International Society for the Study of Emerging Drugs. This is an open access article under 
the CC BY license ( http://creativecommons.org/licenses/by/4.0/ ).

2023). According to self-determination theory (SDT), the growth and 
development of an individual requires the fulfillment of innate human 
psychological needs (“autonomy,” “competence,” and “relatedness”) 
and innate desires (Ryan and Deci, 2000). Meanwhile, the component of 
relatedness, which is separate from competence and autonomy, de-
termines an individual’s tendency to use drugs (Bandura, 1997). Bau-
meister and Leary believe that the "need to belong" is a fundamental 
motivation that people strive to fulfill. If this need is not met, negative 
emotions such as anxiety, depression, and loneliness are likely to arise 
(Baumeister and Leary, 2017). These concepts are widely used in the 
field of drug use (Bandura, 1997; Khorrami et al., 2022). A recent sys-
tematic review found that the level of exposure to trauma throughout 
life is associated with increased rates of drug use (Herron and Venner, 
2023). The results of a study in 41 low- and middle-income countries 
show that high levels of drug use are significantly associated with an 
increased likelihood of psychological distress among adolescents (Tian 
et al., 2021). Recent qualitative research findings in Iran also showed 
that positive and negative mood states, as well as interpersonal factors, 
are the main reasons for addicts returning to drug use (Kaviyani et al., 
2023). Gender roles and cultural expectations often shape the dynamics 
of intimacy and emotional relationships within families. Previous 
research in Iran has demonstrated that gender inequality within marital 
and familial structures can have profound psychological and behavioral 
consequences (Haghani, Williams, and Sosa, 2025). These findings 
suggest that sociocultural patterns of intimacy and emotional connec-
tion may also influence vulnerability to substance use and relapse.
Five stages of drug use have recently been identified: Stage 1: Passive 
user - using drugs to achieve social goals. Stage 2: Active user - to expand 
the social network. Stage 3: Regular abuser - using drugs as a habit. 
Stage 4: Suspected abuser - loss of trust in peers. Stage 5: Hidden abuser - 
complete social withdrawal. These stages suggesting that social 
belonging and intimate relationships may influence the initiation and 
progression of drug use. However, the present data are correlational, 
and causal inferences cannot be drawn from the current study. Users feel 
lonely and use drugs to cope with frustration in human relationships 
(Tam et al., 2018). Feelings of loneliness, anxiety, sadness and hope-
lessness, as well as depression, have been reported with relapse to drug 
use in addicts (Kaviyani et al., 2023). In addition, poor social relation-
ships with others can also lead to drug use (Kaviyani et al., 2023; Molero 
Jurado et al., 2019). Substance use can be a way to build and maintain 
relationships with drug-using peers and intimate partners because 
refusing to use drugs can be perceived as a violation of their relation-
ships (Lo et al., 2019; Ingram et al., 2020).
According to the study by Ahad et al., two major problems were 
identified for young participants of drug rehabilitation centers: “neglect 
by relatives” (88.09 %) and “neglect by family members” (73.81 %), 
which made them feel socially alienated and motivated them to continue 
using drugs (Ahad et al., 2017). Also, in the study of young people by 
Vanrozama, and Gobalakrishnan, it was found that their need for sup-
port and acceptance by other people and the hopelessness and loneliness 
experienced as a result of social isolation underlie their continued drug 
use (Vanrozama and Gobalakrishnan, 2019). Therefore, “relationships” 
was the main reason for the subjects to use drugs. Accordingly, negative 
emotions (e.g., sadness, hopelessness) evoked by poor relationships with 
significant others and even the loss of positive emotions with spouses 
(Bandura, 1997; Lee et al., 2021), with sexual partners (Miller et al., 
2024), and family (Tobler AL, Komro, 2010; Fals-Stewart et al., 2009) 
lead individuals to use drugs to “self-hypnotize” and reduce harm. That 
is, drugs act as psychological substitutes for the lack of intimate 
connection in everyday life (Bandura, 1997). Furthermore, strong 
emotional experiences with loved ones significantly mediate the effects 
of meaning in life and social isolation on drug use, suggesting that when 
such psychological bonds can be established in interpersonal relation-
ships rather than drug use, drug users are likely to develop meaning in 
life and reduce feelings of social isolation, thereby increasing the like-
lihood of quitting drugs (Lee et al., 2021). Therefore, the first aim of the 
present study is to investigate whether the quality of emotional re-
lationships in the family and in the marital relationship predicts relapse 
to drug use in Iranian addicts.
In addition, the current study examines whether internet emotional 
connection can predict relapse to drug use. In relation to such behaviors, 
a study by Chan et al. showed that relationships can act as a “double- 
edged sword” (Chan et al., 2019). Relationships with people may affect 
individuals’ substance use in both negative and positive ways. For 
example, establishing unrealistic emotional connections in virtual and 
online contexts has not only caused disruptions in psychological func-
tions such as low self-esteem, introversion, anxiety, and depression, but 
also caused weaknesses in social relationships, such as shyness, social 
phobia, loneliness, and social isolation (Oliva et al., 2012). The results of 
the research show that the psychosocial profile of people who abuse the 
Internet includes low self-esteem, interpersonal problems (introversion), 
emotional problems (depression), as well as academic, family, and work 
problems (Chak and Leing, 2004; Clark, Frith, and Demi, 2004; Mor-
ahan-Martin and Schumaker, 2000; Wang, 2001; Yang, 2001) that can 
be the basis for drug use. Both problems (alcohol and drug use and 
Internet use) have caused great social concerns today. So much so that 
these problems are the subject of study in the latest edition of the Eu-
ropean School Survey Project on Alcohol and Other Drugs (ESPAD) 
(Mokinaro et al., 2020). However, there are still many uncertainties to 
be investigated about the establishment of healthy and unhealthy 
emotional relationships and its relationship with drug abuse, and con-
tradictory data have been reported in some previous studies (Urbiola 
and Est´e vez, 2015). Therefore, the second aim of the present study is to 
investigate whether relapse to drug use is predicted by internet 
emotional connection.
No study has been conducted in Iran so far in the field of examining 
the types of emotional relationships that justify the causes and foun-
dations of continuous drug use. Also, numerous and extensive foreign 
studies have been conducted in this regard and extensive, diverse, and 
scattered results have been obtained, and in none of these studies has the 
multiple relationship of family, couple, and online emotional relation-
ships been put together in the form of a coherent model among drug 
users. However, the relationships between psychological variables are 
multivariate, and a detailed examination of these relationships requires 
modeling studies (Khorrami et al., 2019). SEM is well-suited for 
analyzing complex but linear multivariate relationships, which would 
enhance conceptual clarity without misrepresenting the analytical 
framework. Therefore, based on the above research and theoretical 
literature, in the present study, a model of multiple relationships of types 
of emotional relationships (family, couple, and internet) and relapse to 
drug use was designed (Fig. 1; 2).
Method
This study has applied aims, uses a descriptive-correlational design, 
analyzes data with Structural Equation Modeling (SEM), and adopts a 
cross-sectional time frame. The statistical population of this research 
includes addicted individuals aged 24 to 65 years and older with sub-
stance abuse and addiction. The socio-statistics of this study were all 
substance users in NA in Bojnord city/ North Khorasan province/ Iran: 
2024. From this population, 384 drug users (traditional: opioids/ in-
dustrial: Benzodiazepines, Crack/cocaine, Club drugs) were selected 
through available sampling. Individuals were selected as respondents 
using purposive sampling. In this study, G.Power software was used to 
determine the sample size. The results of the analyses related to this 
software indicated that "the power of analysis for a correlation test using 
structural equation modeling requires a minimum sample size of 384 for 
a minimum statistical power of 0.8, which allocates an alpha level of 
0.05, with a medium effect size (d = 0.5), but SEM-specific power 
considerations are preferable. Based on the rule-of-thumb of 10–40 cases 
per observed variable (Kline, 2023), 14 observed variables would sug-
gest 140–560 participants; our sample of 350 is within this range. To 
M. Khorrami et al.                                                                                                                                                                                                                              Emerging Trends in Drugs, Addictions, and Health 5 (2025) 100183 
2

account for attrition and improve precision, 384 participants were 
recruited purposively. The inclusion criteria for the research were: 1. 
Individuals must be addicted to at least one narcotic substance; 2. they 
must be in complete mental and psychological health; 3. they must 
answer all questionnaire questions clearly and accurately. The exclusion 
criteria for the research included: 1. having a psychiatric disorder; 2. 
Lack of consent to continue participating in the research; and 3. Failure 
to provide clear and accurate answers to the questionnaire questions. 
The variables studied in this research included marital intimacy, family 
intimacy, internet emotional relationships, and individuals with a ten-
dency towards drug addiction. The time frame for data collection, 
analysis, and final report writing in this research was from August 3, 
2024 to December 31, 2024. Considering the quantitative na

---

# Web-Outreach-and-NPS--Expanding-Harm-Reduction_2025_Emerging-Trends-in-Drugs.pdf

M.Bassi EmergingTrendsinDrugs,Addictions,andHealth5(2025)100187
Web Outreach and NPS: Expanding Harm Reduction Through On- 
line Engagement in St. Petersburg 
L. Aleksei 
European Network of People who Use Drugs (EuroNPUD); E-mail address: 
alexei.lahov@gmail.com 
Introduction: The emergence of new psychoactive substances (NPS) 
and evolving drug markets in Russia necessitates innovative harm re- 
duction strategies. The St. Petersburg Charitable Fund "Humanitarian 
Action" developed a pioneering web outreach program to engage people 
who use drugs (PWUD) online, particularly those who are not reached 
by traditional services. 
Methods: Using online platforms, including Darknet forums and Tele- 
gram instant messenger, trained outreach workers engaged with PWUD 
to provide harm reduction information, counseling, and referrals. The 
project integrated peer-based strategies and maintained anonymity to 
build trust and accessibility. Data were collected on interactions, reach, 
and referrals. 
Results: Between 2020 and 2022, the web outreach team contacted 
more than 2,000 individuals, with a signiﬁcant share reporting NPS use. 
Online communication led to increased uptake of oﬄine harm reduction 
services and improved knowledge of safer use practices. Engagement 
with harder-to-reach populations, such as those using synthetic cathi- 
nones, was especially notable. 
Conclusions: Web outreach represents a vital expansion of harm reduc- 
tion, especially in contexts of repressive drug policies and limited access 
to health services. The experience of "Humanitarian Action" underscores 
the potential of digital strategies to connect with marginalized PWUD 
and address emerging drug trends. 
doi: 10.1016/j.etdah.2025.100190 
Amanita Muscaria and Pantherina – Beneﬁt or Danger? Danger 
Isoxazole Containing Amanita, Present Situation and Prospects for 
the Legality of It in Europe 
E. Alexandrova,M. Vishnevskii 
Center for Innovative Mycological Research (CIMI); E-mail address: 
elena9162978663@gmail.com 
Introduction: The popularity of the red ﬂy agaric in the past 10 years 
has led not only to a positive impact on the inhabitants of Europe and 
Asia, but also to a number of hospitalizations and even deaths. Indepen- 
dent macrodosing and combination with other entheogens is especially 
dangerous. 
Methods: Based on the available literature, as well as independent ﬁeld 
studies on volunteers, as well as police and hospitals data. 
Results: Tables of the most dangerous combinations of Red and Panther 
ﬂy agaric with other plant and chemical entheogens were compiled. A 
graph of the frequency of hospitalization of patients with poisoning with 
substances of red and panther ﬂy agaric for 2023-2025 is presented. A 
list of side eﬀects of red and panther ﬂy agaric during microdosing has 
been compiled. 
Conclusions: Despite the enormous beneﬁts of red and panther ﬂy agar- 
ics in the treatment of somatic and mental diseases, the uncontrolled use 
of ﬂy agaric macrodoses, and especially their combination with various 
other entheogens, can lead to a dangerous outcome. 
doi: 10.1016/j.etdah.2025.100191 
Novel Psychoactive Substances: Update of the French Addictovigi- 
lance Network Data 
A. Autellet,C. Eiden,A. Batisse,C. Lacroix,J. Micallef,N. Fouilhe, 
H. Peyrière 
CHU Montpellier, France; E-mail address: c-eiden@chu-montpellier.fr 
Introduction: In France, Novel Psychoactive Substances (NPS) compli- 
cations are assessed by the Addictovigilance network through Spon- 
taneous Reports (SRs) and annual pharmacoepidemiologic surveys 
(DRAMES: death survey and OPPIDUM: consumptions assessment). 
Aim: To update addictovigilance data on NPS by extraction and anal- 
ysis of data from SRs, OPPIDUM and DRAMES surveys. 
Results: The number of NPS-related complications (604 in 2023) has 
doubled in 4 years, especially psychiatric disorders and dependence, 
acute intoxications and respiratory depression related to synthetic opi- 
oids. The most commonly used NPS are cathinones, cannabinoids and 
dissociatives. From 2016 to 2023, 431 subjects (mainly men (92.5%, 
median age: 36 years) using NPS were included in OPPIDUM survey, 
with an increase from 0.3% to 1.7%. They are polydrug users in 76.3%. 
Cathinones are reported by 83% of participants and 37% presented with 
NPS use disorder. From 2012 to 2022, 108 NPS-related deaths were in- 
cluded in DRAMES survey, rising from 3 cases to 14. Most were men 
(95%) with a median age of 38 years, involving mainly stimulant NPS 
(81%). 
Conclusions: An expansion of NPS use is observed, with a fast turnover 
of substances and a higher risk of death in some populations (Intra- 
venous use, polydrug user). Continued monitoring NPS complications is 
essential. 
doi: 10.1016/j.etdah.2025.100192 
MDPHiP, the Synthetic Cathinone Associated to Intoxication Cases 
in Italy: Preclinical In Vivo Study, Comparison with Analogues and 
In Silico Approach 
M. Bassi 
University of Ferrara, Ferrara, Italy; E-mail address: marta.bassi@unife.it 
Introduction: 3,4-Methylendioxy-alpha-pyrrolidinoisohecanophenone 
(MDPHiP) is a synthetic cathinone structurally related to MDPHP and 
MDPV. It was recently seized by Italian authorities and its consump- 
tion, alone or in combination with other substances, was associated with 
human intoxications. Despite this, there is a lack of information on its 
pharmaco-toxicological eﬀect and pharmacokinetic proﬁle. 
Methods: The acute eﬀects of MDPHiP (0.01-20 mg/kg; i.p.) on senso- 
rimotor responses, core temperature, spontaneous locomotion, aggres- 
siveness, cardiovascular and cardiorespiratory parameters were investi- 
gated in male mice and compared to MDPV and MDPHP. The in silico 
ADMET proﬁle of MDPHiP and its metabolic pathway was predicted by 
the ADMET Predictor. 
Results: In mice, MDPHiP induced sensorimotor and small temperature 
alterations, increased locomotion, and caused a strong increase of ag- 
gressiveness. High doses induced tachycardia, tachypnea, hypertension 
and reduction of SpO2 and pulse distension. Hydroxylation and opening 
of the pyrrolidin ring and demethylenylation were predicted for MD- 
PHiP, estimated to inhibit CYP2D6. 
Conclusions: The behavioural and cardiovascular eﬀects of MDPHiP 
in mice align with its analogues and are reﬂected in the symptoms ob- 
served during intoxications, which conﬁrms the risks associated with its 
consumption. Moreover, it appears crucial the preclinical research on 
the eﬀects and the pharmacokinetic proﬁle of newly emerged NPS to 
contribute to the ﬁeld. 
doi: 10.1016/j.etdah.2025.100193 
2
