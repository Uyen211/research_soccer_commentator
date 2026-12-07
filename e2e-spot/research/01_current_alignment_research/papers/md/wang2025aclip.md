=== PAGE 1 ===

IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
625
ActionCLIP: Adapting Language-Image Pretrained
Models for Video Action Recognition
Mengmeng Wang , Jiazheng Xing, Jianbiao Mei , Graduate Student Member, IEEE,
Yong Liu , Member, IEEE, and Yunliang Jiang
Abstract— The canonical approach to video action recognition
dictates a neural network model to do a classic and standard
1-of-N majority vote task. They are trained to predict a fixed set
of predefined categories, limiting their transferability on new
datasets with unseen concepts. In this article, we provide a
new perspective on action recognition by attaching importance
to the semantic information of label texts rather than simply
mapping them into numbers. Specifically, we model this task
as a video-text matching problem within a multimodal learning
framework, which strengthens the video representation with more
semantic language supervision and enables our model to do
zero-shot action recognition without any further labeled data
or parameters’ requirements. Moreover, to handle the deficiency
of label texts and make use of tremendous web data, we propose
a new paradigm based on this multimodal learning framework
for action recognition, which we dub “pre-train, adapt and fine-
tune.” This paradigm first learns powerful representations from
pre-training on a large amount of web image-text or video-text
data. Then, it makes the action recognition task to act more
like pre-training problems via adaptation engineering. Finally,
it is fine-tuned end-to-end on target datasets to obtain strong
performance. We give an instantiation of the new paradigm,
ActionCLIP, which not only has superior and flexible zero-
shot/few-shot transfer ability but also reaches a top performance
on general action recognition task, achieving 83.8% top-1
accuracy on Kinetics-400 with a ViT-B/16 as the backbone. Code
is available at https://github.com/sallymmx/ActionCLIP.git.
Index
Terms— Adapter,
multimodal
framework,
new
paradigm, video action recognition, video classification.
I. INTRODUCTION
V
IDEO action recognition is the first step of multimedia
video understanding, and it has been an active research
area in recent years. We have observed that it mainly went
through two stages, feature engineering and architecture
engineering. Since there was no sufficient data for learning
high-quality models before the birth of large datasets like
Manuscript received 4 March 2022; revised 10 November 2022, 20 July
2023, and 1 November 2023; accepted 3 November 2023. Date of publication
21 November 2023; date of current version 8 January 2025. This work was
supported by the Hangzhou Major Science and Technology Innovation Project,
China, under Grant 2022AIZD0019. (Mengmeng Wang and Jiazheng Xing
contributed equally to this work.) (Corresponding author: Yong Liu.)
Mengmeng Wang, Jiazheng Xing, Jianbiao Mei, and Yong Liu are with the
Laboratory of Advanced Perception on Robotics and Intelligent Learning,
College of Control Science and Engineering, Zhejiang University, Hangzhou
310027,
China
(e-mail:
mengmengwang@zju.edu.cn;
jiazhengxing@
zju.edu.cn; jianbiaomei@zju.edu.cn; yongliu@iipc.zju.edu.cn).
Yunliang Jiang is with the School of Computer Science and Technology,
Zhejiang Normal University, Jinhua 321004, China (e-mail: jyl2022@zjnu.cn).
Digital Object Identifier 10.1109/TNNLS.2023.3331841
Fig. 1.
Visualization of the attention map of the adopted multimodal
framework and the conventional unimodal framework. The vision models are
kept the same. The unimodal model attaches a linear layer in the end. All
models are fine-tuned on the Kinetics-400. The attention of two videos is
presented and labels are on the right. Our framework could focus more on
the action subjects than the unimodal framework due to the help of introducing
language information.
Kinetics [1], early methods focused on the feature engineering,
where researchers considered the temporal information inside
the videos and used their knowledge to design specific
hand-crafted representations [2], [3]. Then, with the advent
of deep neural networks and large benchmarks, we are
now in the second stage, architecture engineering. Lots of
well-designed networks sprang up by reasonably absorbing
the temporal dimension like two-stream networks [4], [5],
[6], 3-D convolutional neural networks (CNN) [1], [7], [8],
[9], compute-efficient networks [10], [11], [12], [13], and
transformer-based networks [14], [15], [16].
Though the features and network architectures have been
well-studied in the last few years, they are trained to predict
a fixed set of predefined categories within a unimodal
framework without considering the label text information. This
predetermined manner limits their generality and employment
since additional labeled training data is required to transfer
to any other new and unseen concepts. Instead of directly
2162-237X © 2023 IEEE. Personal use is permitted, but republication/redistribution requires IEEE permission.
See https://www.ieee.org/publications/rights/index.html for more information.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 2 ===

626
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
mapping labels to numbers like traditional works, learning
from the raw text will be a promising solution which could be
a much broader source of supervision and provide a more
comprehensive representation. Reminiscent of how humans
do this job, we can recognize both known and unknown
videos by associating the semantic information from the visual
appearance to natural language sources rather than numbers.
In this article, we explore the natural language supervision in a
multimodal framework with two objectives: 1) strengthening
the representation of the traditional action recognition with
more semantic language supervision and 2) enabling our
model to realize zero-shot transfer without any further labeled
data or parameters’ requirements. Our multimodal framework
includes two separate unimodal encoders for videos and
labels and a similarity calculation module. The training
objective is to pull the pairwise video and label representations
close to each other, thus the learned representations will
be more semantic than unimodal methods. As shown in
Fig. 1, the attention learned by our framework is highly
concentrated and correlated with the action subject, while
the traditional unimodal pipeline has more unnecessary
distractions or even unrelated attentions. In the inference
phase, it becomes a video-text matching problem rather than a
classical 1-of-N majority vote task and is capable of zero-shot
prediction.
However, labels of existing fully-supervised action recogni-
tion datasets are always too succinct to construct rich sentences
for language learning. Collecting and annotating new video
datasets require huge storage resources and enormous human
effort and time. On the other hand, a sea of videos with
noisy but rich text labels are stored and generated on the
web every day. Is there a way to utilize the abundant web
data for action recognition? The most direct and intuitive way
is pre-training. Actually, using pre-training to energize the
abundant web data is lucubrated in multimodal learning [17],
[18], [19]. It first pre-trains a fixed architecture on large, noisy
datasets to learn robust general-purpose features and then fine-
tunes or prompts to various downstream tasks. Nevertheless,
the progress of these weakly supervised pre-trained models
is not well exploited in the video action recognition field.
It is still standard practice to pre-train models with crowded-
labeled ImageNet rather than raw large-scale web resources.
Could learning directly from web data result in a similar
breakthrough in action recognition? We excitedly find that a
recent work ViViT [14] gives an encouraging answer where
they obtain a 2.2% improvement on Kinetics-400 by pre-
training their model with a large JFT dataset [20] which has
300M images and more than 375M noisy labels. However,
their usage is conventional by regarding JFT as a larger pre-
training dataset than ImageNet and does not exploit the raw
text features, i.e., still a unimodal setting. Besides, it is not
easy to pre-train with a large magnitude of web data. It is
expensive on storage hardware, computational resources, and
experiment cycles.1 We will not discard the rich information of
the texts since they are what we seek for solving the difficulty
of word-rare labels. These noisy labels could make the learning
of label words become feasible.
1Dosovitskiy et al. [21] report that pre-training a ViT-H/14 model on JFT
takes 2.5k TPUv3-core-days.
Could we directly adapt a pre-trained multimodal model
into this task, avoiding the above dilemma? We find this
is possible. Formally, we define a new paradigm “pre-train,
adapt, and fine-tune” for video action recognition. Although
it is appealing to pre-train the whole model end-to-end with
large-scale video-text datasets such as HowTo100M [22],
we are restricted by the enormous computation cost. Luckily,
we find it is also worked to use a pre-trained model. Here,
we use the word “pre-train” rather than “pre-trained” in the
new paradigm to keep the pre-training function. Then, instead
of adjusting the pre-trained model in specific benchmarks
by substituting the final classification layers and objective
functions, we reformulate our task to look more like those
solved during the original pre-training procedure via adapters.
The adapter is similar to but broader than the prompt in
natural language processing (NLP). The adapter in this article
includes the input, features, and architecture adjustment, while
the prompt of NLP is often limited to the input modification.
In fact, prompt-based learning [23] is regarded as a sea change
to NLP, but both prompt and adapter are not active in vision
tasks, especially has not been exploited in action recognition.
We believe they will have attractive prospects in many vision-
text-related tasks and explore them in action recognition
here. Finally, we fine-tune the whole model on target
datasets. We implement an instantiation of this paradigm,
ActionCLIP, which employs CLIP [17] as the pre-trained
model. It obtains a top performance of 83.8% top-1 accuracy
on Kinetics-400. Our contributions can be summarized
as follows.
1) We propose a new paradigm for action recognition,
which we dub “pre-train, adapt, and fine-tune.” In this
paradigm, we could directly reuse powerful large-scale
web data pre-trained models by designing appropriate
adapters and enlarging the generality and employment
of the model in zero-shot/few-shot situations.
2) To reuse the excellent image-text pre-trained model,
we master the video essence of action recognition by
exploring various visual temporal modeling adapters
and extending the succinct labels with multiple textual
adapters.
3) Comprehensive experiments demonstrate the potential
and effectiveness of our method, which consistently
outperforms the state-of-the-art methods on several
public benchmark datasets.
II. RELATED WORKS
We have observed that video action recognition mainly
went through two stages, feature engineering and architecture
engineering. In the first stage, lots of hand-craft descriptors are
designed for spatiotemporal representations, like 3DHOG [2]
and Dense Trajectories [3]. However, these features lack
generalization since they are not end-to-end learned in
large-scale datasets. Now we are in the second stage,
architecture engineering. We coarsely classify these architec-
tures into four categories, two-stream networks, 3-D CNNs,
compute-efficient networks, and transformer-based networks.
We introduce the four types in the following. Besides, we also
briefly introduce the vision-text multimodality in action
recognition.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 3 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
627
A. Two-Stream Networks
Two-stream-based methods [4], [5], [6], [24] are introduced
by modeling appearance and dynamics separately with two
networks and fusing two streams through the middle or at
last. Among these methods, Simonyan and Zisserman [25]
first propose the two-stream ConvNet architecture with both
spatial and temporal networks. Temporal segment networks
(TSN) [4] offer a sparse temporal sampling strategy for the
two-stream structure and fuse the two streams by a weighted
average at the end. Feichtenhofer et al. [24] study the fusion
strategies in the middle of the two streams in order to obtain
the spatiotemporal features. However, these methods always
fuse the learned features and final predictions from multiple
segments using weighted or average sum simply, making it
inferior to temporal-relationship modeling.
B. 3-D CNN-Based Networks
It is intuitive to learn spatiotemporal features from RGB
frames directly with 3-D CNNs [1], [7], [8], [9], [26]
which extend the common 2-D CNNs with an extratemporal
dimension. [27] is a pioneer work to use 3-D CNNs for
action recognition, but the network is not deep enough to
show its potential. C3D [8] extends [27] to a deeper 3-D
network, VGG16. However, with tremendous parameters to
be optimized and a lack of high-quality, large-scale datasets,
the performance of C3D remains unsatisfactory. Then, I3D
[1] inflates the ImageNet pre-trained 2-D kernel into 3-D to
capture spatiotemporal features and models motion features
with another flow stream. I3D achieves very competitive
performance in benchmark datasets with the help of the large-
scale Kinetics dataset and the two-stream setting. Slowfast [7]
involves a slow path to capture spatial semantics and a fast path
to capture motion at fine temporal resolution. More recently,
Feichtenhofer proposes X3D [28] to progressively expand a
tiny base 2-D image architecture into a spatiotemporal one by
expanding along multiple possible axes. Although 3-D CNN-
based methods have achieved state-of-the-art performance,
they are still hard to train and challenging to deploy.
C. Compute-Efficient Models
Due to the heavy computational burden of 3-D CNNs,
many compute-efficient networks are designed to find the
trade-off between precision and speed [10], [11], [12], [13],
[29], [30], [31], [32], [33]. Tran et al. [11] and Xie et al.
[12] discuss several forms of spatiotemporal convolutions,
including employing 3-D convolution in early layers and 2-D
convolution in deeper layers (bottom-heavy) or reversed the
combinations (top-heavy). P3D [34], S3D [12], and R(2 + 1)D
[11] try to reduce the cost of 3-D convolution by decomposing
it into 2-D spatial convolution and 1-D temporal convolution.
TSM [35] introduces the temporal convolution by shifting
part of the channels along the temporal dimension. STM [10]
directly adds the spatiotemporal features and motion encoding
together by treating the two kinds of features as independent
and complementary representations. TEA [13] uses motion
features to recalibrate the spatiotemporal features and enhance
the motion pattern.
D. Transformer-Based Networks
Recently, transformer-based networks [14], [15], [16], [36],
[37] bring a lot of attentions. They employ and modify
recent strong vision transformers to jointly encode the
spatial and temporal features. For example, [14] and [15]
explore multiple structures to effectively encode the temporal
features like joint spatiotemporal attention which forwards
all spatiotemporal tokens extracted from the video, factorized
encoder which consists of two separate spatial and temporal
transformer encoders, and so on. Yet, these transformer-based
works mainly focus on the structure design rather than the
unimodal framework change, without considering the semantic
information contained in the labels. Unlike them, this is our
core insight. We propose a new paradigm “pre-trained, adapt,
and fine-tune” based on a video-text multimodal learning
framework for action recognition, which sheds light on the
language modeling of label words.
E. Vision-Text Multimodality Models
Vision-text multimodality has been a hot topic in several
vision-text-related fields recently, like pre-training [19], [38],
vision-text retrieval [39], [40], and so on. Among them,
one of the most influential works is contrastive language-
image pre-training (CLIP) [17], which is a large-scale
multimodal approach that proposes to learn transferable visual
features with natural language supervision, trained on a
massive amount of image-caption pairs. To exploit the strong
representation power of CLIP, lots of works have emerged
recently, like [41], [42], [43], [44], [45], [46], [47], [48],
which demonstrate that CLIP is actually a very useful tool to
improve the performance of vast areas even like audio [42] and
point cloud [45]. A comprehensive review of the multimodal
models and CLIP-based works is beyond the scope of this
article, and please refer to the recent surveys [49], [50],
[51] for more details. The most attractive characteristics of
CLIP to us are the multimodal framework and the large-scale
training process. Instead of treating the vision part of CLIP
as pre-trained weights and attaching a linear classifier layer
as the traditional unimodal framework, we further propose
to model the video action recognition task as a multimodal
contrastive learning (MCL) problem within a multimodal
pipeline, which is not explored before for this task. Under
this pipeline, we make an effort to transfer the power of CLIP
to our video task by a new “pre-train, adapt, and fine-tune”
paradigm. It is worth mentioning the concept of prompt [23],
which means an engineering technology to adapt the large
pre-trained language models to new tasks by converting the
downstream dataset into the format of the pre-training task.
Zhou et al. [52] propose to model a prompt’s context words
with learnable vectors while the entire pre-trained parameters
are fixed. Bahng et al. [53] explore the visual prompts by
learning a single image perturbation such that a frozen model
prompted with this perturbation performs a new task. In this
article, we instead propose adapters for our vision and text
modality, which is different from the original prompt since
the CLIP in our method is not fully frozen.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 4 ===

628
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
Fig. 2.
Existing unimodal pipeline (a) and our multimodal framework (b).
They are different in the usage of labels. (a) Maps labels into numbers or
one-hot vectors while (b) exploits the semantic information of label text itself
and tries to pull the corresponding video representation close to each other.
F. Adapting in Action Recognition
Video action recognition could be interpreted as a text-
insufficient video-to-text retrieval problem. Therefore, it may
also be feasible to apply vision-text multimodal learning
in this task [54], [55], [56], [57], [58], [59]. For example,
X-CLIP [56] introduces a cross-frame attention module to
model long-range inter-frame dependencies in videos and uses
text prompt generation conditioned on video and text repre-
sentations for better generalization. Vita-CLIP [58] introduces
a learnable video prompting module within the image and
text encoder of CLIP to model temporal cues. Spatiotemporal
adapter (ST-Adapter) [57] proposes a parameter-efficient (ST-
Adapter) for more effectively capitalizing a large pre-trained
image model in video understanding. AIM [59] freezes the
pre-trained image model and adds a few lightweight adapters
for temporal modeling. However, ST-Adapter and AIM only
use the image model of CLIP and attach a linear layer at the
end for classification. Therefore, their model is not capable of
zero-shot generation. Unlike them, in this article, we focus
on the vision-text multimodality learning in general action
recognition and build a bridge for it and zero-shot/few-shot
action recognition. We mainly focus on the adapter design
for both image and text streams to keep the generalization
power of the base model. Besides, our method employs a
three-step adapting paradigm, including “pre-train, adapt, and
fine-tune.” This is distinct from the most recent adapter-based
methods, those that only focus on adaptation like ST-Adapter,
AIM, or fine-tuning [60], or prompting [58]. Note that our
combined three-step “pre-train, adapt, and fine-tune” process
plays a pivotal role in achieving our final performance.
III. METHOD
A. Multimodal Learning Framework
Previous comprehensive video action recognition methods
treat this task as a classic and standard 1-of-N majority
vote problem, mapping labels into numbers. This pipeline
completely ignores the semantic information contained in
the label texts. We instead model this task as a video-
text multimodal learning problem, in contrast to pure video
modeling. We believe learning from the supervision of natural
language could not only enhance the representation power but
also enable flexible zero-shot transfer.
Formally, given an input video x and a label y from a
predefined label set Y, the prior works usually train a model to
predict the conditional probability P(y|x, θ) and turn y into a
number or a one-hot vector to indicate its index of the whole
label set length |Y| as presented in Fig. 2(a). In the inference
phase, the highest-scoring index of the prediction is regarded
as the corresponding category. We try to break this routine and
model the problem as P( f (x, y)|θ), where y is the original
words of the label and f is a similarity function. Then, the
testing is more likely a matching process, and the label words
of the highest similarity score are the classification result
ˆy = arg max
y∈Y
P( f (x, y)|θ).
(1)
As shown in Fig. 2(b), we learn separate unimodal encoders
gV , gW
for video and label words inside a dual-stream
framework. The video encoder gV extracts spatiotemporal
features for the visual modality and could be any well-
designed architectures. The language encoder gW is used to
extract features of input label texts and could be a wide variety
of language models. Then, to pull the pairwise video and
label representations close to each other, we define symmetric
similarities between the two modalities with cosine distances
in the similarity calculation module
s(x, y) =
v⊤w
∥v∥∥w∥,
s(y, x) =
w⊤v
∥w∥∥v∥
(2)
where v = gV (x) and w = gW(y) are encoded features of x
and y, respectively. Then the softmax-normalized video-to-text
and text-to-video similarity scores can be calculated as
px2y
i
(x) =
exp(s(x, yi)/τ)
PN
j=1 exp(s(x, y j)/τ)
p y2x
i
(y) =
exp(s(y, xi)/τ)
PN
j=1 exp(s(y, x j)/τ)
(3)
where τ is a learnable temperature parameter and N is the
number of training pairs. Let qx2y(x), q y2x(y) indicate the
ground-truth similarity scores, where the negative pair has
a probability of 0 and the positive pair has a probability
of 1. Since the amount of videos is much larger than that
of fixed labels, it will inevitably appear multiple videos
belonging to one label in a batch. Therefore, it may exist
more than one positive pair in both q x2y
i
(x) and q y2x
i
(y).
It is not proper to regard similarity score learning as a
1-in-N classification problem with cross-entropy loss. Instead,
we define the Kullback–Leibler (KL) divergence as the video-
text contrastive loss to optimize our framework as
L = 1
2E(x,y)∼D[KL( px2y(x), qx2y(x))
+ KL( py2x(y), q y2x(y))]
(4)
where D is the whole training set. Based on the multimodal
framework, we can simply carry out zero-shot prediction as
the normal testing process in (1).
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 5 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
629
Fig. 3.
Illustration of the zero-shot inference procedure.
Zero-Shot Transfer: In the multimodal learning framework,
when a model is trained, it could make zero-shot predictions
as shown in Fig. 3. Given a new testing dataset with its full
label set with M labels, we first extract its label features
W = [w0, w2, . . . , wM−1] via the language encoder gW. Then,
for a testing video, we obtain its feature v with video encoder
gV . The similarity of v with every label feature in W is
calculated by (2). The final label assigned to v is the one that
has the maximal similarity with v. In contrast, the conventional
unimodal models are not capable of zero-shot transfer like our
framework. They need to retrain or fine-tune the model on a
new dataset because they contain a fixed number (number of
classes of their training dataset) of fully-connected linear layer
for classification.
B. New Paradigm
When considering the above multimodal learning frame-
work, we need to consider the deficiency of label words. The
most intuitive way is to take advantage of vast web image-text
or video-text data. To cater for this, we propose a new “pre-
train, adapt, and fine-tune” paradigm for action recognition.
1) Pre-Train: As prior arts suggested, pre-training has a
large impact on vision-language multimodal learning [19],
[38], [61], [62]. Since the training data is directly collected
from the web, one of the hot topics is to design appropriate
objectives to handle these noisy data during this procedure.
We find there are mainly three upstream pre-training proxy
tasks in the pre-training procedure: multimodal matching
(MM),
MCL,
and
masked
language
modeling
(MLM).
MM predicts whether a pair of modalities is matched or not.
MCL aims to draw pairwise unimodal representations close
to each other. MLM utilizes the features of both modalities to
predict the masked words. However, this article does not focus
on this step due to the restriction of enormous computation
cost. We directly choose to apply a pre-trained model and
make efforts on the following two steps.
2) Adapt: In this article, we define this step as adjusting
and reformulating the downstream tasks to act more like
the upstream pre-training tasks. Notably, the traditional
practice is adapting the pre-trained model to the downstream
classification task via attaching a new linear layer to the pre-
trained feature extractor, which is reversed to ours. Here,
we make two kinds of adapters, textual adapters and visual
adapters. The former is significant for label text extension.
Given a label y, we first define a set of permissible values
Z, then the adapted textual input y′ is obtained by a filling
function ffill(y, z), where z ∈Z. There are three varieties of
ffill, prefix adapter, cloze adapter, and suffix adapter. They
are classified based on the filling locations. Since the textual
adapter operates on the input, it could also be interpreted as
the prompt [23] in NLP. For the visual adapter, its designation
mainly depends on the pre-trained model. If the model is pre-
trained on video-text data, it is almost no extra reformulation
for the visual part since the model is already trained to output
video representations. While if the model is pre-trained with
image-text data, then we should empower the model to learn
the important temporal relationship of videos. Formally, given
a video x, we introduce the adapter function as ftem(hI(x)),
where hI is the visual encoding network of pre-trained models.
Similarly, ftem has three variants based on where it works
against hI, pre-network adapter, in-network adapter, and post-
network adapter. With the elaborate designation of adapter,
we could even avoid the above unreachable computational
“pre-train” step by keeping the learned ability of a pre-
trained model. Note that in the new paradigm, the pre-trained
model should not be largely modified due to catastrophic
forgetting [63], where the pre-trained model loses its ability
to do things that it was able to do in the pre-training. We also
demonstrate this point in our experiments.
3) Fine-Tune:
When
there
are
sufficient
downstream
training datasets like Kinetics, it is no doubt that fine-tuning on
specific datasets will dramatically improve the performance.
Also, if the adapters introduce extra parameters, it is necessary
to train these parameters and learn with the whole framework
end-to-end.
C. New Paradigm Instantiation Details
Each component of the new paradigm has a wide variety
of choices. As presented in Fig. 4, we show an instantiation
example here and conduct all the experiments with this
instantiation.
We employ a first-hand pre-trained model, CLIP [17] to
avoid the enormous computational resources at the first pre-
training step. Although its visual modality is only trained via
images, it also sparkles in lots of video-related tasks [39],
[41], [43]. Specifically, CLIP is an efficient image-text
representation trained with the MCL task, similar to our
multimodal learning framework. The image encoder hI of
CLIP is a vision transformer ViT [21] and the language
encoder hW
is a transformer [64] with the architecture
modifications described in [65]. The two encoders are
trained with a contrastive objective on a huge dataset of
400 million (image, text) pairs collected from a variety of
publicly available sources on the Internet. We implement our
instantiation model with CLIP for the first step “pre-train,” so
the instantiation is called ActionCLIP, as shown in Fig. 4(a).
Fig. 4(b) shows concrete examples of the textual adapters
used in the instantiation. We define Z to be K discrete
manual sentences which is the most natural way based
on human introspection. Then the adapted input y′ is fed
into the language encoder gW that is the same with pre-
trained language model hW. To explain our vision model,
we first mathematically describe how to directly extract the
videos’ features with the pre-trained image encoder hI of
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 6 ===

630
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
Fig. 4.
Overview of ActionCLIP. (a) Whole architecture, which consists of two single-modal encoders, a similarity calculation module, and all possible
adapter locations. (b)–(g) present the examples or details of the adapters with the same background color according to the locations in (a). Specifically,
(b) shows several examples of the textual adapter. (c) and (d) are the pre-network and in-network visual adapters details, respectively. (e)–(g) give the details
of post-network visual adapters, MeanP, Conv1D, LSTM, and Transf. Note that our model will only use one type of visual adapter at a time, although for
clarity, all visual adapters are presented. Pos. is short for positional.
CLIP here. Given a video with T sampled frames, we first
decompose every frame into N
non-overlapping P × P
patches, so N = HW/P2. Then these patches are flattened
into vector sequences x(s,t) ∈R3P2, where s = 1, . . . , N
indicates the spatial locations and t
=
1, . . . , T is the
input frame index. The original pre-trained image encoder
hI processes the T frames sequentially. The input embedding
vector z0
t of the tth frame is defined as
z0
t = Wx(s,t) + es
(5)
where the superscript of z denotes the layer index and 0 means
the input layer. W is a learnable matrix and es is a learnable
spatial positional embedding. hI consists of Ls stacked blocks
and each block contains a multihead self-attention (MSA)
layer and a multilayer perceptron (MLP) layer, so the output
of the lth block of the tth frame is
ˆzl
t = MSA
LN
zl−1
t

+ zl−1
t
zl
t = MLP
LN
ˆzl
t

+ ˆzl
t
(6)
where LN is the layer normalization. Next, we detail how to
build our vision model gV based on hI with the help of the
three types of visual adapters.
1) Pre-Network Adapter: This type of adapter directly
operates on the inputs before feeding into the encoder,
as shown in Fig. 4(c). We simply combine all spatiotem-
poral tokens x(s,t) extracted from the video together as
X ∈RNT ×3P2, and forward through the visual encoder to
jointly learn spatiotemporal attentions. Except for the spatial
positional embedding es, an extra learnable temporal positional
embedding et will be added to the token embedding to indicate
the frame index. Formally
z0 = WX + es + et.
(7)
Then the output the lth layer of gV is
ˆzl = MSA(LN(zl−1)) + zl−1
zl = MLP(LN(ˆzl)) + ˆzl.
(8)
The vision model gV could use the original pre-trained image
encoder hI with the only change of adding the et. We call this
type Joint for short.
2) In-Network
Adapter:
We
attempt
a
parameter-free
adapter in this type, since changing the network architec-
ture will inevitably face with the catastrophic forgetting
phenomenon [23]. As shown in Fig. 4(d), we introduce
the temporal shift module [35], which shifts part of the
feature channels along the temporal dimension and facilitates
information exchanged among neighboring input frames.
We insert the module between every two adjacent layers of
the vision encoder gV like
zl
c,t = zl
c,t+ϑ,



if 0 ≤c < αC,
ϑ = 1
if αC ≤c < 2αC,
ϑ = −1
if 2αC ≤c < C,
ϑ = 0
(9)
where C is the channel number, l denotes the lth layer, and α
is a hyperparameter to control the shift channel ratio and we
set it as (1)/(8) in this article. The architecture and pre-trained
weights of gV could directly reuse hI since this module brings
no parameters. We abbreviate the operation as Shift.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 7 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
631
3) Post-Network Adapter: In this type, we sequentially
encode spatial and temporal features with two separate
encoders in this adapter. We break them into two successive
modules for two reasons: 1) this manner could decompose
the video-text multimodal learning into image-text multimodal
learning and temporal relationship modeling and 2) temporal
information is better exploited on a higher (more abstract) level
of the network [14], [37]. Specifically, we first concentrate
on spatial representation and then aggregate the temporal
relationships with individual frame-level spatial features. The
former uses a spatial encoder gsp
V which is responsible for
only modeling interactions between tokens extracted from the
same temporal index. We directly use hI without change as
our gsp
V . The extracted frame-level representations zLs
t
∈RD
are then concatenated into Z = [zLs
0 , zLs
1 , . . . , zLs
T ] ∈RT ×D,
where D is the output feature dimension, and then fed
to a temporal encoder gte
V to model interactions between
tokens from different temporal indices. We offer four choices
for gte
V , MeanP, Conv1D, LSTM, and Transf, presented in
Fig. 4(e)–(g). MeanP is short for mean pooling on the obtained
spatial features Z along the temporal dimension, which is the
most naive way. Conv1D is a 1-D temporal convolutional layer
applied on the Z. LSTM is a recurrent neural network with
one LSTM layer to model the temporal information for Z.
Transf means an Lt layer vision transformer modeling on the
temporal dimension. In detail, the input y0 and the output yd
of the dth layer of Transf are calculated as
y0 = WZ + et
ˆyd = MSA(LN(yd−1)) + yd−1
yd = MLP(LN(ˆyd)) + ˆyd
(10)
where et
is a learnable temporal positional embedding.
A residual path is added to the output of Conv1D, LSTM, and
Transf to keep the original features of gsp
V . Since the temporal
dimensions of Conv1D, LSTM, and Transf keep the same with
input Z, the subsequent operations are the same as MeanP.
As demonstrated in Section IV-B, we empirically find that
Transf is the best configuration as the vision adapter, thus
Transf is regarded as our final choice. We attribute this to
the stronger temporal modeling of the temporal transformer
than other options. More detailed analyses are provided
in Section IV-B. Then, we end-to-end fine-tune the whole
network with the training objective (4).
IV. EXPERIMENTS
A. Experimental Setup
1) Network Architectures: Our textual encoder gW follows
that of CLIP which is a 12-layer, 512-wide transformer with
8 attention heads and the activations from the highest layer at
[EOS] are treated as the feature representation w. We use ViT-
B/32 and ViT-B/16 of CLIP’s visual encoder hI. They are all
12-layer vision transformers, with different input patch sizes
of 32 and 16, respectively. The [Class] token of their highest
layers’ outputs are used. We use K = 18 permissible values Z
for textual adapter. For visual adapters, the layer of Conv1D
and LSTM is 1, Transf has Lt = 6 layers. Two versions of
Transf are implemented, and they are different in not using
or using [Class] token. We distinguish them as Transf and
Transfcls.
TABLE I
ABLATION OF THE “Multimodal Framework”
2) Training: We use AdamW optimizer with a base learning
rate of 5 × 10−6 for pre-trained parameters and 5 × 10−5 for
new modules with learnable parameters. Models are trained
with 50 epochs and the weight decay is 0.2. The learning
rate is warmed up for 10% of the total training epochs and
decayed to zero following a cosine schedule for the rest
of the training. The spatial resolution of the input frames
is 224 × 224. We use the same segment-based input frame
sampling strategy as [66] with 8, 16, or 32 frames. Even
the largest model of our method, ViT-B/16, could be trained
with four NVIDIA GeForce RTX 3090 GPUs on Kinetics-400
when inputting eight frames, and the training process takes
about 2.5 days. Compared to X3D and SlowFast, both trained
with 128 GPUs for 256 epochs, our training is much faster
and requires fewer GPUs (∼30).
3) Inference: The input resolution is 224 × 224 in all the
experiments. Following [10], we use multiview inference with
three spatial crops and ten temporal clips of each video only
for the best performance model. The final prediction is from
the averaged similarity scores of all views.
B. Ablation Experiments
In this section, we do extensive ablation experiments to
demonstrate our method with the instantiation, ActionCLIP.
Models in this section use eight-frame input, Transf for
temporal modeling, ViT-B/32 as the backbone, and single-view
testing on Kinetics-400, unless specified otherwise.
1) Is the “Multimodal Framework” Helpful?: To compare
with the traditional video-unimodal 1-of-N classification
model, we implement a variant called unimodality which
has the same backbone, pre-trained weights, and temporal
modeling strategy (before the final linear layer) with our
ActionCLIP. The results are shown in Table I. When
exploiting the semantic information of label texts with our
multimodal learning framework, it dramatically improves the
performance with 2.91% top-1 accuracy gains, demonstrating
that the multimodal framework is helpful to learn powerful
representations for action recognition. We provide the attention
visualizations for both unimodality and our ActionCLIP in
Fig. 1 and supply more samples of ActionCLIP in Fig. 5.
As can be seen, our method could concentrate more on the
action subject (the corresponding human and object) than
unimodality. Notice that our model attends not only to objects
and humans but also to their relationships. For example, in the
“cutting pineapple” samples, the most highlighted region is the
center between the hands and the pineapple.
2) Is the “Pre-Train” Step Important?:
In Table II,
we validate the impact of this step by experimenting with
random initialized or CLIP pre-trained vision and language
encoders. In particular, from the large gap (40.10% versus
78.36%) between model V3 and V4, we find that the visual
encoder needs proper initialization, otherwise the model will
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 8 ===

632
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
Fig. 5.
Attention visualization of our ActionCLIP. Eight sequences of Kinetics-400 are shown. The labels are placed on the left or right beside the frames.
With the semantic language supervision, our model mainly pays attention to where the human action happens.
TABLE II
ABLATION OF THE “Pre-Train” STEP
TABLE III
ABLATION OF THE TEXTUAL Adapter
fail to obtain a strong performance. The language encoder
has a smaller influence, since model V2 could also get
a comparative result (76.63%) compared with model V4
(78.36%). When both the visual and language encoders are
randomly initialized, model V1 is hard to learn a good
representation and drops a large margin of 41.4% from model
V4. Therefore, the final conclusion is that the “pre-train” step
is important, especially for the visual encoder.
3) Is the “Adapt” Step Important?: Table III shows the
results of textual adaptation. It can be seen that using only
the label words drops 0.54% compared with using textual
adapter, demonstrating the validness of this simple, discrete,
and human-comprehensible textual adapter. For the visual
adapter, note that MeanP is the simplest temporal fusion way
and we compare other visual adapters with it. As shown in
Table IV, we find Joint and Shift obviously decrease the
performance by 2.74% and 5.38%, respectively. We believe
the reason is the catastrophic forgetting phenomenon since the
input pattern is changed in Joint and the features of pre-trained
TABLE IV
ABLATION OF THE VISUAL Adapter
image encoder hI are changed in Shift. These operations may
break the original learned strong representations and yield
performance drop. Post-network adapters are more suitable
and safer options to keep the learned character. Specifically,
LSTM and Conv1D cause a negligible top-1 drop but they all
improve the top-5 accuracy. Transfcls and Transf improve the
top-1 results with 1.01% and 1.25%. We choose Transf as our
final visual adapter since it has the best results. In a word, the
designation of adapt is significant since proper adapters could
avoid catastrophic forgetting and maintain the representation
power of existing pre-trained models, giving a shortcut to the
usage of tremendous web data.
4) Is the “Fine-Tune” Step Important?: We demonstrate
this step by separately freezing the parameters of the pre-
trained language encoder hW and image encoder hI. The
results are presented in Table V. When the two encoders are
all frozen and only the visual adapter Transf is trained, the
performance decreases by 6.15% on top-1 accuracy. When
all the parameters are end-to-end fine-tuned, we obtain the
best results of 78.36%. It will have a negative influence on
the accuracy if either of the pre-trained encoders is frozen.
Therefore, the “fine-tune” step is indeed crucial to specific
datasets, which is consistent with our perceptual intuition.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 9 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
633
Fig. 6.
Zero-shot/few-shot results on HMDB-51 (left) and UCF-101 (right). ActionCLIP leads the performance under these hard data-poor circumstances.
It can do zero-shot recognition on all three datasets, while STM and 3-D-ResNet-50 are not available under this condition. Also, ActionCLIP is good at
few-shot classification where the performance gap is obvious compared to the other two methods. Brown dashed lines demonstrate zero-shot accuracy.
TABLE V
IS THE “Fine-Tune” STEP IMPORTANT? “✓” MEANS DO
FINE-TUNING WHILE “×” MEANS FIXING THE PARAMETERS
WITHOUT FINE-TUNING
TABLE VI
INFLUENCE OF BACKBONES AND INPUT FRAMES
5) Backbones and Input Frames: In Table VI, we experi-
ment ActionCLIP with different backbones and input frames’
configurations. The input frames vary from 8, 16, to 32.
Two different backbones are used, ViT-B/32 and ViT-B/16.
The conclusion is intuitive that larger models and more input
frames yield better performance.
C. Runtime Analysis
For different backbones and input frame configurations,
we present their model sizes, FLOPs and inference speeds,
in Table VII. Note, we report the single-view speed for
all models. The textual encoder of all backbones has the
same architecture, which has 37.8M parameters. We show the
whole parameter in the table. Notably, ViT-B/32 has a little
more parameters than ViT-B/16, which comes from the linear
projection layer before feeding into the vision transformer.
TABLE VII
PARAMETERS, FLOPS, AND INFERENCE SPEED COMPARISON.
THE SPEED IS REPORTED FOR SINGLE-VIEW TESTING
ON ONE NVIDIA GEFORCE RTX 3090 GPU
While ViT-B/32 has a much faster inference speed (3.3×)
and fewer FLOPs (4×) than ViT-B/16. Moreover, we provide
two very recent methods for comparison, TimeSformer [15]
and ViViT [14]. Specifically, compared with the highest
configuration of ActionCLIP, TimeSformer-L needs more
input frames (3×) to obtain its best performance, which is
still worse than ActionCLIP (83.8% versus 80.7%) with a large
gap of 3.1%. The computational FLOPs of TimeSformer-L are
similar to our 16-frame input variant, but our performance
is still better than TimeSformer-L with a large margin of
1.9%. Similarly, ViViT has much more computational FLOPs
(2.8×) to obtain its best results with a larger input solution
320 × 320, while ActionCLIP’s input is 224 × 224, and it
surpasses ViViT with 0.3% top-1 accuracy gap and runs
faster (3.1×) than ViViT. The results of ViViT are also pre-
trained on a large-scale pre-training dataset JFT. In addition,
we observe that our ViT-B/32 version is a cost-effective
version that obtains satisfactory performance with the least
GFLOPs compared with all the methods in Table VIII.
In conclusion, ActionCLIP is an efficient and effective method
for action recognition.
D. Zero-Shot/Few-Shot Recognition
In this section, we demonstrate the attractive zero-shot/few-
shot
recognition
ability
of
our
ActionCLIP
(ViT-B/16).
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 10 ===

634
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
TABLE VIII
COMPARISON WITH PREVIOUS WORK ON KINETICS-400. “−” INDICATES THE NUMBERS ARE NOT AVAILABLE FOR US.
“+” IN THE SECOND COLUMN MEANS THE DIFFERENT INPUT OF TWO PATHS OF THE METHOD
TABLE IX
ZERO-SHOT COMPARISON IN HMDB51 WITH KINETICS-400
(K400) PRETRAINED MODEL
We implement two representative methods for comparison,
STM [10] which is a well-designed temporal-encoded 2-D
network, and 3-D-ResNet-50 which is the slow path of
SlowFast [7]. We use eight-frame input, single-view inference
in all models of this section. We validate on UCF-101 and
HMDB-51 with Kinetics-400 pre-trained models (ActionCLIP
uses Transf here). As shown in Fig. 6, the results demonstrate
the strong transfer power of ActionCLIP under these data-poor
conditions, while the traditional unimodality methods are
not able to do zero-shot recognition and their few-shot
performance is ineffective compared with ActionCLIP even
pre-trained on large Kinetics-400. Additionally, we list the
zero-shot performance of ActionCLIP and other two recent
methods X-CLIP [56] and Vita-CLIP [58] in Table IX.
Notably, ActionCLIP achieves superior results, even with
a pre-trained model that may not be the most powerful,
underscoring the effectiveness of our approach.
E. Comparison With State-of-the-Art Methods
In this section, we evaluate the performance of our method
on a diverse set of action recognition datasets: Kinetics-
400 [1], Charades [76], UCF-101 [77], and HMDB-51 [78].
ViT-B/16, Transf adapter, and multiview testing are used in
ActionCLIP. Note that the results of all methods with the same
input resolution of 224 × 224 are used for fair comparison.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 11 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
635
TABLE X
COMPARISON WITH PREVIOUS WORK ON CHARADES. “−” INDICATES
THE NUMBERS ARE NOT AVAILABLE FOR US. “+” IN THE SECOND
COLUMN MEANS THE DIFFERENT INPUT OF TWO PATHS
OF THE METHOD
1) Kinetics-400: Table VIII compares to prior methods on
Kinetics-400. There are five parts in this table, correspond-
ing to 3-D-CNN-based methods, 2-D-CNN-based methods,
transformer-based methods, adapter-based methods, and our
method. According to the table, the third section achieves
better results with strong vision transformers than the first and
second parts. Among them, the first four methods build on
the 12-layer ViT-B/16 model for parameter-accuracy balance,
so do our ActionCLIP. Video Swin is a new transformer
backbone designed for video understanding and it has both
base and large variants. ViViT [14] instead uses a larger model,
24-layer ViT-L for better results. Also, it introduces JFT for
pre-training for further gain. Our ActionCLIP achieves 82.6%
top-1 accuracy with only 16-frame input, which exceeds all
the methods in the first and second parts of the table and most
transformer-based methods that may use more input frames
like 250 frames of ViT-B-VTN [36]. An interesting discovery
is that our top-5 accuracy is always higher than other methods
even with 16-frame input. We think that this benefits from
our multimodal framework’s different inference process, which
calculates the similarity between the semantic representations
of videos and all labels. ActionCLIP further reaches a leading
performance of 83.8% when increasing the input to 32 frames
which exceeds all the other methods, including ViViT-L [14]
and Video Swin-L [73] with larger models. We believe that
more input frames, larger models, and larger input resolutions
will yield better results and leave it to future work. The current
performance of ActionCLIP could already reveal the potential
of the multimodal learning framework and the proposed
new paradigm for action recognition. We also compare our
algorithm with very recent methods such as PromptCLIP
A7 [55], EVL [54], X-CLIP [56], ST-Adapter [57], AIM [59],
ViFi-CLIP [60], and Vita-CLIP [58]. As shown in Table VIII,
ActionCLIP still demonstrates competitive performance and
advantages. ActionCLIP adapts both text and video modalities,
retaining the original multimodal framework, and thereby
preserving zero-shot generalization capabilities. This sets it
apart from existing single-modality transfer methods like
ST-Adapter [57] and AIM [59], which add temporal modeling
to the visual modality and follow traditional approaches by
adding a linear layer for classification. As a result, these
methods lack zero-shot generalization.
TABLE XI
COMPARISON WITH PREVIOUS WORK ON UCF-101 AND HMDB-51.
TOP-1 ACCURACY IS REPORTED. “−” INDICATES THE NUMBERS
ARE NOT AVAILABLE FOR US
2) Charades: This is a dataset with longer-range activities
and it has multiple actions inside every video. We show
Kinetics-400 pre-trained models in Table X. Mean average
precision (mAP) is used for evaluation. ActionCLIP achieves
the top performance of 44.3 mAP, which demonstrates its
effectiveness on multilabel video classification.
3) UCF-101,
HMDB-51:
In
Table
XI,
we
conduct
experiments on the UCF-101 and HMDB-51 to study the
generalization ability of our ActionCLIP. We use Kinetics-
400 pre-trained model and evaluate our method over three
splits and report the averaged results. It demonstrates that our
ActionCLIP achieves superior generalization ability on small
datasets.
V. CONCLUSION
This
article
provides
a
new
perspective
for
action
recognition by regarding it as a video-text multimodal learning
problem. Unlike the canonical approaches that model the task
as a video unimodality classification problem, we introduce
a multimodal learning framework from CLIP to exploit the
semantic information of label texts. Then, we formulate a
new paradigm, i.e., “pre-train, adapt, and fine-tune” to enable
our framework to directly reuse powerful large-scale web
data pre-trained models, greatly reducing the pre-training
cost. We implement an instantiation of the new paradigm,
ActionCLIP, which has a superior performance on both general
and zero-shot/few-shot action recognition. We hope our work
could provide a new perspective for this task, especially raising
attention on language modeling.
In the future, we will continue to improve our method from
several aspects: 1) better textual adapters; 2) stronger visual
backbones; 3) bells and whistles; and 4) more video-related
tasks like video detection and segmentation.
REFERENCES
[1] J. Carreira and A. Zisserman, “Quo vadis, action recognition? A new
model and the kinetics dataset,” in Proc. IEEE Conf. Comput. Vis.
Pattern Recognit. (CVPR), Jul. 2017, pp. 6299–6308.
[2] A. Klaeser, M. Marszalek, and C. Schmid, “A spatio-temporal descriptor
based on 3D-gradients,” in Proc. 19th Brit. Mach. Vis. Conf. Durham,
U.K.: British Machine Vision Association, 2008, pp. 1–275.
[3] H. Wang, A. Kläser, C. Schmid, and C.-L. Liu, “Dense trajectories and
motion boundary descriptors for action recognition,” Int. J. Comput. Vis.,
vol. 103, no. 1, pp. 60–79, May 2013.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 12 ===

636
IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, VOL. 36, NO. 1, JANUARY 2025
[4] L. Wang et al., “Temporal segment networks: Towards good practices
for deep action recognition,” in Proc. Eur. Conf. Comput. Vis. Springer,
2016, pp. 20–36.
[5] C. Feichtenhofer, A. Pinz, and A. Zisserman, “Convolutional two-stream
network fusion for video action recognition,” in Proc. IEEE Conf.
Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, pp. 1933–1941.
[6] Y. Wang, M. Long, J. Wang, and P. S. Yu, “Spatiotemporal pyramid
network for video action recognition,” in Proc. IEEE Conf. Comput.
Vis. Pattern Recognit. (CVPR), Jul. 2017, pp. 1529–1538.
[7] C. Feichtenhofer, H. Fan, J. Malik, and K. He, “SlowFast networks for
video recognition,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV),
Oct. 2019, pp. 6202–6211.
[8] D. Tran, L. Bourdev, R. Fergus, L. Torresani, and M. Paluri, “Learning
spatiotemporal features with 3D convolutional networks,” in Proc. IEEE
Int. Conf. Comput. Vis. (ICCV), Dec. 2015, pp. 4489–4497.
[9] H. Wang, D. Tran, L. Torresani, and M. Feiszli, “Video modeling with
correlation networks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern
Recognit. (CVPR), Jun. 2020, pp. 352–361.
[10] B. Jiang, M. Wang, W. Gan, W. Wu, and J. Yan, “STM: Spatiotemporal
and motion encoding for action recognition,” in Proc. IEEE/CVF Int.
Conf. Comput. Vis. (ICCV), Oct. 2019, pp. 2000–2009.
[11] D. Tran, H. Wang, L. Torresani, J. Ray, Y. LeCun, and M. Paluri,
“A closer look at spatiotemporal convolutions for action recognition,”
in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., Jun. 2018,
pp. 6450–6459.
[12] S. Xie, C. Sun, J. Huang, Z. Tu, and K. Murphy, “Rethinking
spatiotemporal feature learning: Speed-accuracy trade-offs in video
classification,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2018,
pp. 305–321.
[13] Y. Li, B. Ji, X. Shi, J. Zhang, B. Kang, and L. Wang, “TEA: Temporal
excitation and aggregation for action recognition,” in Proc. IEEE/CVF
Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 909–918.
[14] A. Arnab, M. Dehghani, G. Heigold, C. Sun, M. Luˇci´c, and C. Schmid,
“ViViT: A video vision transformer,” in Proc. IEEE/CVF Int. Conf.
Comput. Vis., 2021, pp. 6836–6846.
[15] G. Bertasius, H. Wang, and L. Torresani, “Is space-time attention all
you need for video understanding?” 2021, arXiv:2102.05095.
[16] H. Fan et al., “Multiscale vision transformers,” 2021, arXiv:2104.11227.
[17] A. Radford et al., “Learning transferable visual models from natural
language supervision,” 2021, arXiv:2103.00020.
[18] L. Yuan et al., “Florence: A new foundation model for computer vision,”
2021, arXiv:2111.11432.
[19] J. Li, R. R. Selvaraju, A. D. Gotmare, S. Joty, C. Xiong, and S. Hoi,
“Align before fuse: Vision and language representation learning with
momentum distillation,” 2021, arXiv:2107.07651.
[20] C. Sun, A. Shrivastava, S. Singh, and A. Gupta, “Revisiting unreasonable
effectiveness of data in deep learning era,” in Proc. IEEE Int. Conf.
Comput. Vis. (ICCV), Oct. 2017, pp. 843–852.
[21] A. Dosovitskiy et al., “An image is worth 16 × 16 words: Transformers
for image recognition at scale,” 2020, arXiv:2010.11929.
[22] A. Miech, D. Zhukov, J.-B. Alayrac, M. Tapaswi, I. Laptev, and J. Sivic,
“HowTo100M: Learning a text-video embedding by watching hundred
million narrated video clips,” in Proc. IEEE/CVF Int. Conf. Comput.
Vis. (ICCV), Oct. 2019, pp. 2630–2640.
[23] P. Liu, W. Yuan, J. Fu, Z. Jiang, H. Hayashi, and G. Neubig, “Pre-
train, prompt, and predict: A systematic survey of prompting methods
in natural language processing,” 2021, arXiv:2107.13586.
[24] C. Feichtenhofer, A. Pinz, and R. P. Wildes, “Spatiotemporal multiplier
networks for video action recognition,” in Proc. IEEE Conf. Comput.
Vis. Pattern Recognit. (CVPR), Jul. 2017, pp. 4768–4777.
[25] K. Simonyan and A. Zisserman, “Two-stream convolutional networks for
action recognition in videos,” in Proc. Adv. Neural Inf. Process. Syst.,
2014, pp. 568–576.
[26] A. Diba et al., “Spatio-temporal channel correlation networks for
action classification,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2018,
pp. 284–299.
[27] S. Ji, W. Xu, M. Yang, and K. Yu, “3D convolutional neural networks
for human action recognition,” IEEE Trans. Pattern Anal. Mach. Intell.,
vol. 35, no. 1, pp. 221–231, Jan. 2013.
[28] C. Feichtenhofer, “X3D: Expanding architectures for efficient video
recognition,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.
(CVPR), Jun. 2020, pp. 203–213.
[29] S. Kumawat, M. Verma, Y. Nakashima, and S. Raman, “Depthwise
spatio-temporal STFT convolutional neural networks for human action
recognition,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 44, no. 9,
pp. 4839–4851, Sep. 2022.
[30] Y. Xu, H. Cao, K. Mao, Z. Chen, L. Xie, and J. Yang, “Aligning
correlation information for domain adaptation in action recognition,”
IEEE Trans. Neural Netw. Learn. Syst., early access, Oct. 18, 2022, doi:
10.1109/TNNLS.2022.3212909.
[31] Q. Wang, Q. Hu, Z. Gao, P. Li, and Q. Hu, “AMS-Net: Modeling
adaptive
multi-granularity
spatio-temporal
cues
for
video
action
recognition,” IEEE Trans. Neural Netw. Learn. Syst., early access,
Oct. 12, 2023, doi: 10.1109/TNNLS.2023.3321141.
[32] Z. Zheng, G. An, S. Cao, D. Wu, and Q. Ruan, “Collaborative and
multilevel feature selection network for action recognition,” IEEE Trans.
Neural Netw. Learn. Syst., vol. 34, no. 3, pp. 1304–1318, Mar. 2023.
[33] Z. Zheng, G. An, D. Wu, and Q. Ruan, “Global and local knowledge-
aware attention network for action recognition,” IEEE Trans. Neural
Netw. Learn. Syst., vol. 32, no. 1, pp. 334–347, Jan. 2021.
[34] Z. Qiu, T. Yao, and T. Mei, “Learning spatio-temporal representation
with pseudo-3D residual networks,” in Proc. IEEE Int. Conf. Comput.
Vis. (ICCV), Oct. 2017, pp. 5533–5541.
[35] J. Lin, C. Gan, and S. Han, “TSM: Temporal shift module for efficient
video understanding,” in Proc. IEEE/CVF Int. Conf. Comput. Vis.
(ICCV), Oct. 2019, pp. 7083–7093.
[36] D. Neimark, O. Bar, M. Zohar, and D. Asselmann, “Video transformer
network,” 2021, arXiv:2102.00719.
[37] G. Sharir, A. Noy, and L. Zelnik-Manor, “An image is worth 16 × 16
words, what is a video worth?” 2021, arXiv:2103.13915.
[38] J. Lei et al., “Less is more: CLIPBERT for video-and-language learning
via sparse sampling,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern
Recognit. (CVPR), Jun. 2021, pp. 7331–7341.
[39] H. Fang, P. Xiong, L. Xu, and Y. Chen, “CLIP2Video: Mastering video-
text retrieval via image CLIP,” 2021, arXiv:2106.11097.
[40] A. Miech, I. Laptev, and J. Sivic, “Learning a text-video embedding
from incomplete and heterogeneous data,” 2018, arXiv:1804.02516.
[41] H. Luo et al., “CLIP4Clip: An empirical study of CLIP for end to
end video clip retrieval and captioning,” Neurocomputing, vol. 508,
pp. 293–304, Oct. 2022.
[42] H.-H. Wu, P. Seetharaman, K. Kumar, and J. P. Bello, “Wav2CLIP:
Learning robust audio representations from clip,” in Proc. IEEE
Int. Conf. Acoust., Speech Signal Process. (ICASSP), May 2022,
pp. 4563–4567.
[43] M. Narasimhan, A. Rohrbach, and T. Darrell, “CLIP-it! Language-
guided video summarization,” 2021, arXiv:2107.00650.
[44] C. Wang, M. Chai, M. He, D. Chen, and J. Liao, “CLIP-NeRF: Text-
and-image driven manipulation of neural radiance fields,” in Proc.
IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2022,
pp. 3835–3844.
[45] R. Zhang et al., “PointCLIP: Point cloud understanding by CLIP,”
in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR),
Jun. 2022, pp. 8552–8562.
[46] M. Li et al., “CLIP-event: Connecting text and images with event
structures,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.
(CVPR), Jun. 2022, pp. 16420–16429.
[47] M. V. Conde and K. Turgutlu, “CLIP-art: Contrastive pre-training for
fine-grained art classification,” in Proc. IEEE/CVF Conf. Comput. Vis.
Pattern Recognit. Workshops (CVPRW), Jun. 2021, pp. 3956–3960.
[48] M. Tang, Z. Wang, Z. Liu, F. Rao, D. Li, and X. Li, “CLIP4Caption:
CLIP for video caption,” in Proc. 29th ACM Int. Conf. Multimedia,
Oct. 2021, pp. 4858–4862.
[49] F. Chen et al., “VLP: A survey on vision-language pre-training,” 2022,
arXiv:2202.09061.
[50] Y. Du, Z. Liu, J. Li, and W. Xin Zhao, “A survey of vision-language
pre-trained models,” 2022, arXiv:2202.10936.
[51] Z. Gan, L. Li, C. Li, L. Wang, Z. Liu, and J. Gao, “Vision-
language pre-training: Basics, recent advances, and future trends,” 2022,
arXiv:2210.09263.
[52] K. Zhou, J. Yang, C. C. Loy, and Z. Liu, “Learning to prompt for vision-
language models,” Int. J. Comput. Vis., vol. 130, no. 9, pp. 2337–2348,
Sep. 2022.
[53] H.
Bahng,
A.
Jahanian,
S.
Sankaranarayanan,
and
P.
Isola,
“Exploring visual prompts for adapting large-scale models,” 2022,
arXiv:2203.17274.
[54] Z. Lin et al., “Frozen clip models are efficient video learners,” in Proc.
Eur. Conf. Comput. Vis. Springer, 2022, pp. 388–404.
[55] C. Ju, T. Han, K. Zheng, Y. Zhang, and W. Xie, “Prompting visual-
language models for efficient video understanding,” in Proc. Eur. Conf.
Comput. Vis. Springer, 2022, pp. 105–124.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


=== PAGE 13 ===

WANG et al.: ActionCLIP: ADAPTING LANGUAGE-IMAGE PRETRAINED MODELS
637
[56] B. Ni et al., “Expanding language-image pretrained models for general
video recognition,” in Proc. Eur. Conf. Comput. Vis. Springer, 2022,
pp. 1–18.
[57] J. Pan, Z. Lin, X. Zhu, J. Shao, and H. Li, “ST-Adapter: Parameter-
efficient image-to-video transfer learning,” in Proc. Adv. Neural Inf.
Process. Syst., vol. 35, 2022, pp. 26462–26477.
[58] S. T. Wasim, M. Naseer, S. Khan, F. S. Khan, and M. Shah, “Vita-
CLIP: Video and text adaptive CLIP via multimodal prompting,” 2023,
arXiv:2304.03307.
[59] T. Yang, Y. Zhu, Y. Xie, A. Zhang, C. Chen, and M. Li, “AIM:
Adapting image models for efficient video action recognition,” 2023,
arXiv:2302.03024.
[60] H. Rasheed, M. U. Khattak, M. Maaz, S. Khan, and F. S. Khan,
“Fine-tuned CLIP models are efficient video learners,” in Proc.
IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2023,
pp. 6545–6554.
[61] J. Lu, D. Batra, D. Parikh, and S. Lee, “ViLBERT: Pretraining task-
agnostic visiolinguistic representations for vision-and-language tasks,”
2019, arXiv:1908.02265.
[62] W. Kim, B. Son, and I. Kim, “ViLT: Vision-and-language transformer
without convolution or region supervision,” 2021, arXiv:2102.03334.
[63] M.
McCloskey
and
N.
J.
Cohen,
“Catastrophic
interference
in
connectionist networks: The sequential learning problem,” in Psychology
of Learning and Motivation, vol. 24. Amsterdam, The Netherlands:
Elsevier, 1989, pp. 109–165.
[64] A. Vaswani et al., “Attention is all you need,” in Proc. Adv. Neural Inf.
Process. Syst., 2017, pp. 5998–6008.
[65] A. Radford et al., “Language models are unsupervised multitask
learners,” OpenAI Blog, vol. 1, no. 8, p. 9, 2019.
[66] L. Wang et al., “Temporal segment networks for action recognition
in videos,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 41, no. 11,
pp. 2740–2755, Nov. 2019.
[67] X. Wang, R. Girshick, A. Gupta, and K. He, “Non-local neural
networks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.,
Jun. 2018, pp. 7794–7803.
[68] C. Yang, Y. Xu, J. Shi, B. Dai, and B. Zhou, “Temporal pyramid network
for action recognition,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern
Recognit. (CVPR), Jun. 2020, pp. 591–600.
[69] X. Li, Y. Wang, Z. Zhou, and Y. Qiao, “SmallBigNet: Integrating core
and contextual views for video classification,” in Proc. IEEE/CVF Conf.
Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 1092–1101.
[70] Z. Liu, L. Wang, W. Wu, C. Qian, and T. Lu, “TAM: Temporal adaptive
module for video recognition,” 2020, arXiv:2005.06803.
[71] Z. Liu et al., “TEINet: Towards an efficient architecture for video
recognition,” in Proc. AAAI Conf. Artif. Intell., 2020, vol. 34, no. 7,
pp. 11669–11676.
[72] L. Wang, Z. Tong, B. Ji, and G. Wu, “TDN: Temporal difference
networks for efficient action recognition,” in Proc. IEEE/CVF Conf.
Comput. Vis. Pattern Recognit. (CVPR), Jun. 2021, pp. 1895–1904.
[73] Z. Liu et al., “Video Swin transformer,” 2021, arXiv:2106.13230.
[74] S. Alfasly, C. K. Chui, Q. Jiang, J. Lu, and C. Xu, “An effective video
transformer with synchronized spatiotemporal and spatial self-attention
for action recognition,” IEEE Trans. Neural Netw. Learn. Syst., early
access, Jul. 20, 2022, doi: 10.1109/TNNLS.2022.3190367.
[75] Y. Li et al., “MViTv2: Improved multiscale vision transformers for
classification and detection,” in Proc. IEEE/CVF Conf. Comput. Vis.
Pattern Recognit. (CVPR), Jun. 2022, pp. 4804–4814.
[76] G. A. Sigurdsson, G. Varol, X. Wang, A. Farhadi, I. Laptev, and
A. Gupta, “Hollywood in homes: Crowdsourcing data collection for
activity understanding,” in Proc. Eur. Conf. Comput. Vis. Springer, 2016,
pp. 510–526.
[77] K. Soomro, A. R. Zamir, and M. Shah, “UCF101: A dataset of 101
human actions classes from videos in the wild,” 2012, arXiv:1212.0402.
[78] H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, and T. Serre, “HMDB: A
large video database for human motion recognition,” in Proc. Int. Conf.
Comput. Vis., Nov. 2011, pp. 2556–2563.
[79] B. Zhou, A. Andonian, A. Oliva, and A. Torralba, “Temporal relational
reasoning in videos,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2018,
pp. 803–818.
[80] X. Wang and A. Gupta, “Videos as space-time region graphs,” in Proc.
Eur. Conf. Comput. Vis. (ECCV), 2018, pp. 399–417.
[81] C.-Y. Wu, C. Feichtenhofer, H. Fan, K. He, P. Krähenbühl, and
R. Girshick, “Long-term feature banks for detailed video understand-
ing,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR),
Jun. 2019, pp. 284–293.
[82] N. Hussein, E. Gavves, and A. W. M. Smeulders, “Timeception for
complex action recognition,” in Proc. IEEE/CVF Conf. Comput. Vis.
Pattern Recognit. (CVPR), Jun. 2019, pp. 254–263.
[83] L. Wang, W. Li, W. Li, and L. Van Gool, “Appearance-and-relation
networks for video classification,” in Proc. IEEE/CVF Conf. Comput.
Vis. Pattern Recognit., Jun. 2018, pp. 1430–1439.
[84] D. He et al., “STNet: Local and global spatial–temporal modeling for
action recognition,” in Proc. AAAI Conf. Artif. Intell., 2019, vol. 33,
no. 1, pp. 8401–8408.
Mengmeng Wang received the B.S. and M.S.
degrees in control science and engineering from
Zhejiang University, Hangzhou, Zhejiang, China,
in 2015 and 2018, respectively, where she is
currently
pursuing
the
Ph.D.
degree
with
the
Laboratory of Advanced Perception on Robotics and
Intelligent Learning, College of Control Science and
Engineering.
Her research interests include visual tracking,
action
recognition,
computer
vision,
and
deep
learning.
Jiazheng
Xing
received the B.S. degree from
Chongqing University, Chongqing, China, in 2021.
He is currently pursuing the M.S. degree with the
Laboratory of Advanced Perception on Robotics
and Intelligent Learning, College of Control Science
and Engineering, Zhejiang University, Hangzhou,
China.
His research interests include action recognition,
computer vision, and deep learning.
Jianbiao Mei (Graduate Student Member, IEEE)
received the B.S. degree in control science and
engineering from Zhejiang University, Hangzhou,
Zhejiang, China, in 2021, where he is currently
pursuing the Ph.D. degree with the Laboratory
of Advanced Perception on Robotics and Intel-
ligent Learning, College of Control Science and
Engineering.
His research interests include segmentation and
scene understanding.
Yong
Liu
(Member, IEEE) received the B.S.
degree in computer science and engineering and the
Ph.D. degree in computer science from Zhejiang
University, Hangzhou, Zhejiang, China, in 2001 and
2007, respectively.
He is currently a Professor at the Institute of
Cyber-Systems and Control, Zhejiang University.
His main research interests include robot perception
and
vision,
deep
learning,
big
data
analysis,
and multisensor fusion. His research interests on
machine learning, computer vision, information
fusion, and robotics.
Yunliang
Jiang
received the Ph.D. degree in
computer science and technology from Zhejiang
University, Hangzhou, China, in 2006.
He is currently a Professor with the School
of Computer Science and Technology, Zhejiang
Normal University, Jinhua, China, and also with the
School of Information Engineering, Huzhou Univer-
sity, Huzhou, China. His research interests include
intelligent information processing and geographic
information systems.
Authorized licensed use limited to: Zhejiang University. Downloaded on February 11,2025 at 01:57:28 UTC from IEEE Xplore.  Restrictions apply. 


