// Introduction, related work and method. Numbers here come from cited sources, not from our experiments.
const { P, H1, H2, EQ, BUL } = require("./ieee");

function introduction() {
  return [
    H1("Introduction"),
    P("Chronic non-communicable diseases killed at least 43 million people in 2021, about three quarters of all deaths unrelated to the pandemic. Of the 18 million who died before the age of 70, 82% lived in low- and middle-income countries [1]. Type 2 diabetes lies upstream of a large share of this burden. Over years it raises the risk of chronic kidney disease (CKD), heart failure (HF) and stroke, and once these conditions appear they interact with one another and with the risk of death. The history that comes before them is usually already in routine electronic health records (EHRs), as long and irregularly spaced sequences of diagnoses, prescriptions and laboratory results. In principle, that history should allow clinicians to identify patients at risk well before diagnosis."),
    P("Transformers have become the usual way to learn from such sequences. Encoder models in the style of BERT, among them BEHRT [2], Med-BERT [3], CEHR-BERT [4] and Hi-BEHRT [5], improved the prediction of individual diseases. Generative models such as Foresight [9], ETHOS [10] and Delphi-2M [11] now forecast entire health trajectories, and time-to-event foundation models such as MOTOR [8] and SurvivEHR [12] handle censoring and competing risks. What keeps these models out of routine care is less their accuracy than the difficulty of checking why they reach a given prediction."),
    P("We see three open problems. First, explanations are usually produced after training, as attention maps or gradient attributions, and their faithfulness to the model is seldom tested [16], [18], [19]. Second, these explanations rank input codes for a single prediction; they do not say *when* in a patient's history the relevant evidence was recorded, although timing is exactly what matters for early intervention. Third, the models that handle time-to-event structure are not explainable, and the explainable ones predict a fixed horizon. We are not aware of a model that is time-aware, handles competing risks and is explainable by construction, with its explanations checked against a known truth."),
    P("This paper makes four contributions:", { after: 20 }),
    BUL("**XTRA**, an e*X*plainable *T*ime-aware t*RA*jectory transformer. Each event is encoded by the patient's age when it was recorded and by its distance from the prediction time, with no position index. The model outputs cause-specific discrete-time hazards for CKD, HF and stroke, with death as a competing risk."),
    BUL("**Additive Evidence Pooling (AEP)**, an output layer that writes every hazard logit as the exact sum of an age baseline and signed per-event contributions. The explanation comes out of the same forward pass as the prediction, and contributions can be summed over time windows."),
    BUL("A **ground-truth evaluation protocol** built on a simulator whose disease drivers and causal time windows are known. It measures whether an explanation finds the true drivers, ignores correlated decoys and respects *when* the evidence occurred."),
    BUL("An evaluation of discrimination, calibration, early-warning lead time, transfer to a shifted external site, subgroup performance, explanation faithfulness and a component-by-component ablation, against classical, recurrent and BEHRT-style baselines. The code, including a MIMIC-IV loader [24], is released."),
  ];
}

function related() {
  return [
    H1("Related Work"),
    H2("Transformers for EHR risk prediction"),
    P("BEHRT [2] treated a patient's diagnoses as sentences made of visits, with age and position embeddings. Med-BERT [3] pretrained on 28 million patients and gained most where labelled data were scarce. CEHR-BERT [4] added artificial time tokens and reported that each time component improved prediction, while Hi-BEHRT [5] used a hierarchical encoder to reach records spanning decades. TransformEHR [6] predicted every diagnosis at the next visit with an encoder-decoder. Disease-specific models followed, including an explainable heart-failure transformer [7], a survival transformer for mortality in heart failure [13] and a time-to-event model of CKD progression [14]. A 2026 review of 53 studies of structured-EHR foundation models found that only 26% tested transfer to an external dataset and that none described clinical deployment [21]."),
    H2("Trajectory and competing-risk models"),
    P("Generative transformers forecast trajectories over many steps. Foresight [9] modelled concepts extracted from free text for 811,336 patients, ETHOS [10] predicted outcomes zero-shot from tokenised timelines, and Delphi-2M [11] estimated rates for more than 1,000 diseases and was validated externally on 1.9 million Danish records. Competing risks were handled earlier by DeepHit [32] and by discrete-time neural survival models [33], and more recently at foundation-model scale by MOTOR [8] and SurvivEHR [12]. Studies of long-context models report that irregular gaps between events and repeated codes degrade performance on EHRs [22]."),
    H2("Explainability for clinical sequence models"),
    P("RETAIN [15] introduced reverse-time attention as a means of interpretation, but attention weights need not reflect what drives a prediction [16]. Gradient methods such as integrated gradients [17] are faithful to the model in theory, yet they depend on the choice of baseline and are noisy for discrete codes. Reviews conclude that the quality of explanations for EHR models is rarely evaluated formally [19], and post hoc explainers have been criticised for offering false reassurance [18]. In Delphi-2M, Shapley-style attributions exposed biases learnt from the training data rather than certifying the model [11]. The work closest to ours pairs a time-aware transformer with attention visualisation for chronic-disease onset, but it does not test faithfulness, model competing risks or validate externally [25]."),
  ];
}

function method() {
  return [
    H1("Method"),
    H2("Problem formulation"),
    P("For patient *i* at a landmark (prediction) time *L*, the history is a set of events {(c_{j}, a_{j}, Δ_{j})}. Here *c* is a code (diagnosis, medicine, laboratory band or static attribute), *a* is the patient's age when it was recorded, and Δ is the number of months between the event and *L*. For each disease *k* ∈ {CKD, HF, stroke} and for death *d*, the 60 months after *L* are split into *T* = 10 bins of 6 months, and the model outputs cause-specific discrete-time hazards *h*_{kt} = σ(*z*_{kt}). The cumulative incidence of disease *k* by bin *t*, with death as a competing event, is"),
    EQ("figures/eq/eq1.png", "F_k(t)=sum_{s<=t} h_{ks} prod_{u<s}(1-h_{ku})(1-h_{du})"),
    P("and the 5-year risk is *F*_{k}(10). A patient who already has disease *k* at *L* is excluded from the likelihood and the evaluation for that disease only.", { noIndent: true }),
    H2("Time-aware event embedding"),
    P("Each event is embedded as the sum of a code embedding, a type embedding and two continuous time encodings:"),
    EQ("figures/eq/eq2.png", "e_j=E_c[c_j]+E_tau[tau_j]+phi_a((a_j-60)/10)+phi_Delta(log(1+Delta_j))"),
    P("where φ(*x*) = [ω_{0}*x* + β_{0}, sin(Ω*x* + β)] is a Time2Vec encoding [20]. We use no position index, so the model sees elapsed time rather than the order in which codes happened to be entered. The embedded events pass through two pre-norm transformer layers [29] with four heads and width 64, giving contextual states *h*_{j}.", { noIndent: true }),
    H2("Additive Evidence Pooling"),
    P("For each outcome *k*, AEP learns a gate that decides *whether an event counts* and, for every time bin, a signed evidence value that says *how much it counts* (bias terms omitted):"),
    EQ("figures/eq/eq3.png", "g_jk = sigma(w_k^T h_j + beta_k); v_jkt = u_kt^T h_j"),
    EQ("figures/eq/eq4.png", "z_kt = b_kt + f_kt(a_L) + sum_j g_jk v_jkt"),
    P("Here *f*_{k} is a small network of the age at the landmark, *a*_{L}, which acts as an explicit demographic baseline. The gates are independent sigmoids rather than a softmax. With a softmax, (4) becomes a weighted *average*: every event inherits a share of a common offset, and its credit then reflects attention rather than evidence. We first built AEP that way and saw exactly this behaviour; Section V-D quantifies it. Because (4) is a sum, the contribution of event *j* to outcome *k* is exactly *c*_{jk} = Σ_{t} *g*_{jk}*v*_{jkt}, and the baseline plus the contributions reproduce the log-hazard with no approximation. Summing *c*_{jk} over the events that fall within a window of Δ gives a **temporal explanation**: how much of the present risk comes from the last six months, the last two years, or older records. Context still enters through *h*_{j}, so the credit given to an event can depend on the rest of the record. Credits are signed, so protective events such as an SGLT2-inhibitor prescription can lower risk.", { noIndent: true }),
    H2("Training objective"),
    P("With *T*_{ik} the bin of the event or censoring time, δ_{ik} the event indicator and *m*_{ik} the disease mask, the model minimises the cause-specific discrete-time negative log-likelihood [33]:"),
    EQ("figures/eq/eq5.png", "L = -sum_{i,k} m_ik [ sum_{t<T_ik} log(1-h_ikt) + delta_ik log h_{ik,T_ik} ]"),
    P("Death has its own hazard term in the sum, so censored patients and those who die first are kept in the analysis rather than discarded.", { noIndent: true }),
  ];
}

module.exports = { introduction, related, method };
