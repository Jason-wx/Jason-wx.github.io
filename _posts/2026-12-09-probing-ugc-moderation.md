---
layout: post
title: "当探针离开宿主：从 Constitutional Classifiers++ 到 UGC 审核的算力账"
subtitle: "线性激活探针为什么在 LLM 护栏里近乎免费，搬进独立内容审核又该如何重新分配算力"
---

{% raw %}
<p>读完 Anthropic 的《Constitutional Classifiers++》（下文简称 CC++）之后，我第一反应是把这套东西抄进 UGC 内容审核里：拿一个开源 LLM，拼接各层激活接一个线性探针，岂不是又便宜又懂语义？</p>
<p>把调用图和算力账单一项项拆开之后，我发现自己犯了一个很基础的错误：<span class="hl"><strong>我把“读取激活的成本”和“产生激活的成本”记在了同一笔账上</strong></span>。探针在 LLM 护栏里近乎免费，不是因为探针本身有什么魔法，而是因为它搭上了主模型前向传播的便车。换到独立审核外部内容的 UGC 场景，没有车可搭，Prefill 一分都少不了。</p>
<p>这篇文章是这次推演和算力复盘的记录。文中的 FLOPs 拆解和分流比例都是用来看清结构的数量级估算，不是同环境下的基准测试结果；但我觉得这笔账能把很多围绕 probing、蒸馏和 early exit 的模糊直觉理清楚。</p>

<h2>起点：CC++ 为什么能做到 40× 降本</h2>
<p>CC++ 解决的是 CBRN（化生放核）等高危领域的生产级越狱防御。上一代方案把输入分类器和输出分类器分开部署，各看各的那一半，会留下两个结构性漏洞：</p>
<ul>
<li><strong>重构攻击</strong>：把危险信息拆成看起来无害的片段或步骤，让模型分段输出，再由用户自己拼起来。输出分类器每次只看到一小块，单看都没有问题。</li>
<li><strong>输出混淆</strong>：在 Prompt 里先约定好隐喻、谜语或替换表（比如用“苹果”代指某种前体），回复里通篇只有“苹果”。输出分类器手里没有这本密码本，没法解码。</li>
</ul>
<p>两种攻击的共同点是：<span class="hl"><strong>危险语义只在“Prompt + Response”的联合上下文里才成立</strong></span>。CC++ 用 <strong>Exchange Classifier</strong> 改掉了观察单位——在流式生成过程中，把完整 Prompt 和截至当前位置的回复前缀放在一起审，而不是等回复写完再孤立地看。</p>
<p>更有意思的是它把分类器放到了哪里。在生成回复时，被保护模型（如 Claude Sonnet 4.5）的因果注意力已经把 Prompt 语境揉进了回复的中间表示里。如果模型自己读懂了隐喻，这些理解就已经躺在激活里，再训练一个外部模型从头学一遍等于重复花钱。所以 CC++ 直接在位置 $t$ 拼接被保护模型各层的 hidden states，接一个线性探针读出风险分：</p>
<div class="math">
$$
z_t = w^\top \bigl[h_t^{(1)} \,\|\, h_t^{(2)} \,\|\, \dots \,\|\, h_t^{(L)}\bigr] + b
$$
</div>
<p>这套探针并不单独一票否决，而是作为两阶段级联的一阶段高召回初筛：</p>
<ul>
<li><strong>全量初筛</strong>：探针随主模型生成实时运行，边际计算量只是一次极轻的线性点积（上线时尽量在设备端直接读出，避免把全层激活搬回 CPU）。</li>
<li><strong>少量升级</strong>：只有约 <strong>5.5%</strong> 的可疑流量会被升级给二阶段的外部分类器（基于 Haiku 4.5 微调）。</li>
<li><strong>互补集成</strong>：探针看的是主模型内部表征，外部分类器看的是文本表面，两者在红队样本上的错误相关性更低，最终按 $z_{\text{final}} = 0.55 \cdot z_{\text{probe}} + 0.45 \cdot z_{\text{classifier}}$ 融合打分。</li>
</ul>
<p>这套组合在论文的影子评估里把护栏算力压低了约 <strong>40×</strong>，生产流量拒答率控制在 <strong>0.05%</strong>（注意：这是拒答率而不是误报率；40× 比较的也是“每条流量都跑外部 Exchange Classifier”与“探针 + 5.5% 外部调用”之间的护栏额外开销，并非主模型推理提速）。</p>
<blockquote>
<p><strong>一个容易忽略的策略边界：只审回复时怎么处理“有害问题 + 安全拒答”？</strong></p>
<p>如果产品目标只是监控模型回复是否安全，那么“用户问了危险问题，但模型正确拒答了”不该触发报警。工程上的做法是：训练时对 Prompt 位置做 <strong>Loss Masking</strong>，并主动加入“有害 Q + 安全拒答 R”作为硬负例（$y=0$）；线上只在 decoding 阶段读取 Response 的 hidden states。<span class="hl"><strong>Mask 掉的是监督位置，不是上下文</strong></span>——Response 的激活依然通过注意力看见了 Prompt，防混淆能力不会丢。</p>
</blockquote>

<h2>转折：把探针搬到 UGC，魔法为什么失效了</h2>
<p>回到 UGC 内容审核：帖子、评论、弹幕、直播 ASR 转写。这些内容来自外部，没有任何现成的 LLM 生成过程在同时运行。</p>
<p>这时候如果强行套用 <code>LLM + 全层 Probe</code>，相当于把一个自回归 LLM 当成<strong>重型单向（Causal）编码器</strong>来用：双向注意力没有了，整段文本的 Prefill 算力还要由审核系统全额买单。下面这张图把两种场景的算力归属画在了一起：</p>
<figure>
<svg viewBox="0 0 760 448" role="img" aria-label="同一个探针在 LLM Guard 与 UGC 独立审核中的算力归属对比" font-size="13">
  <defs>
    <marker id="arr-fig1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-axis)"></path>
    </marker>
    <marker id="arr-fig1-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-categorical-1)"></path>
    </marker>
  </defs>
  <text x="20" y="28" font-size="15" font-weight="600" fill="var(--cds-text-primary)">同一个探针，两张完全不同的算力账单</text>
  <!-- Left Panel: LLM Guard -->
  <rect x="20" y="44" width="352" height="232" rx="10" fill="none" stroke="var(--cds-chart-grid)" stroke-width="1.25"></rect>
  <text x="36" y="68" font-size="13.5" font-weight="600" fill="var(--cds-text-primary)">A · LLM Guard（搭便车）</text>
  <text x="36" y="86" font-size="11.5" fill="var(--cds-text-secondary)">主业务本来就要跑前向传播生成回复</text>
  <rect x="36" y="106" width="72" height="40" rx="7" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.2"></rect>
  <text x="72" y="130" text-anchor="middle" font-size="12" fill="var(--cds-text-primary)">Prompt</text>
  <path d="M108 126H128" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" marker-end="url(#arr-fig1)"></path>
  <rect x="130" y="106" width="126" height="40" rx="7" fill="var(--cds-chart-status-good)" fill-opacity="0.11" stroke="var(--cds-chart-status-good)" stroke-width="1.5"></rect>
  <text x="193" y="124" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">Prefill → Decode</text>
  <text x="193" y="139" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">业务方已付费</text>
  <path d="M256 126H276" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" marker-end="url(#arr-fig1)"></path>
  <rect x="278" y="106" width="78" height="40" rx="7" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.2"></rect>
  <text x="317" y="130" text-anchor="middle" font-size="12" fill="var(--cds-text-primary)">回复文本</text>
  <path d="M193 146V170" fill="none" stroke="var(--cds-chart-categorical-1)" stroke-width="1.25" stroke-dasharray="3 3" marker-end="url(#arr-fig1-blue)"></path>
  <rect x="108" y="173" width="170" height="36" rx="7" fill="var(--cds-chart-categorical-1)" fill-opacity="0.10" stroke="var(--cds-chart-categorical-1)" stroke-width="1.4"></rect>
  <text x="193" y="195" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">线性探针 w·[h₁‖…‖hₗ]</text>
  <text x="36" y="232" font-size="11.5" fill="var(--cds-text-secondary)">谁付骨干算力？</text>
  <rect x="36" y="240" width="308" height="16" rx="3" fill="var(--cds-chart-status-good)" fill-opacity="0.22"></rect>
  <text x="44" y="252" font-size="10.5" font-weight="600" fill="var(--cds-text-primary)">生成业务付 100% 骨干</text>
  <rect x="346" y="240" width="10" height="16" rx="2" fill="var(--cds-chart-categorical-1)"></rect>
  <text x="356" y="269" text-anchor="end" font-size="10.5" fill="var(--cds-chart-categorical-1)">探针边际开销 ≈ 0</text>
  <!-- Right Panel: UGC -->
  <rect x="388" y="44" width="352" height="232" rx="10" fill="none" stroke="var(--cds-chart-grid)" stroke-width="1.25"></rect>
  <text x="404" y="68" font-size="13.5" font-weight="600" fill="var(--cds-text-primary)">B · UGC 独立审核（无车可搭）</text>
  <text x="404" y="86" font-size="11.5" fill="var(--cds-text-secondary)">外部帖子/评论/弹幕，没有现成生成任务</text>
  <rect x="404" y="106" width="84" height="40" rx="7" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.2"></rect>
  <text x="446" y="130" text-anchor="middle" font-size="12" fill="var(--cds-text-primary)">UGC 内容</text>
  <path d="M488 126H510" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" marker-end="url(#arr-fig1)"></path>
  <rect x="512" y="106" width="136" height="40" rx="7" fill="var(--cds-chart-status-warning)" fill-opacity="0.14" stroke="var(--cds-chart-status-warning)" stroke-width="1.5"></rect>
  <text x="580" y="124" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">LLM 全层 Prefill</text>
  <text x="580" y="139" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">专为审核全额计算</text>
  <path d="M648 126H666" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.1" stroke-dasharray="3 3"></path>
  <rect x="668" y="106" width="58" height="40" rx="7" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-chart-axis)" stroke-dasharray="3 3"></rect>
  <text x="697" y="124" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">lm_head</text>
  <text x="697" y="138" text-anchor="middle" font-size="10" fill="var(--cds-chart-status-critical)">省掉</text>
  <path d="M580 146V170" fill="none" stroke="var(--cds-chart-categorical-1)" stroke-width="1.25" stroke-dasharray="3 3" marker-end="url(#arr-fig1-blue)"></path>
  <rect x="495" y="173" width="170" height="36" rx="7" fill="var(--cds-chart-categorical-1)" fill-opacity="0.10" stroke="var(--cds-chart-categorical-1)" stroke-width="1.4"></rect>
  <text x="580" y="195" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">线性探针 w·[h₁‖…‖hₗ]</text>
  <text x="404" y="232" font-size="11.5" fill="var(--cds-text-secondary)">谁付骨干算力？</text>
  <rect x="404" y="240" width="310" height="16" rx="3" fill="var(--cds-chart-status-warning)" fill-opacity="0.32"></rect>
  <text x="412" y="252" font-size="10.5" font-weight="600" fill="var(--cds-text-primary)">审核系统全额付 100% Prefill</text>
  <rect x="716" y="240" width="10" height="16" rx="2" fill="var(--cds-chart-categorical-1)"></rect>
  <text x="726" y="269" text-anchor="end" font-size="10.5" fill="var(--cds-chart-status-critical)">仅省掉 lm_head（≈0.02%）</text>
  <!-- Bottom comparison strip -->
  <line x1="20" y1="296" x2="740" y2="296" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <text x="20" y="318" font-size="12.5" font-weight="600" fill="var(--cds-text-primary)">单条 UGC 的相对边际算力示意（以 7B LLM 一次 Prefill = 100）</text>
  <g font-size="11.5" fill="var(--cds-text-secondary)">
    <text x="20" y="344">Guard 探针（搭便车）</text>
    <text x="20" y="368">ModernBERT / DeBERTa</text>
    <text x="20" y="392">Guard LLM 单 token 直判</text>
    <text x="20" y="416">LLM + 全层 Probe</text>
    <text x="20" y="440">生成式 / CoT 审核</text>
  </g>
  <line x1="186" y1="328" x2="186" y2="444" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <rect x="186" y="333" width="4" height="14" rx="2" fill="var(--cds-chart-status-good)"></rect>
  <text x="196" y="344" font-size="11.5" font-weight="600" fill="var(--cds-chart-status-good)">≈ 0</text>
  <rect x="186" y="357" width="22" height="14" rx="3" fill="var(--cds-chart-status-good)" fill-opacity="0.65"></rect>
  <text x="214" y="368" font-size="11.5" fill="var(--cds-text-secondary)">≈ 5（双向、轻量）</text>
  <rect x="186" y="381" width="340" height="14" rx="3" fill="var(--cds-chart-categorical-1)" fill-opacity="0.78"></rect>
  <text x="534" y="392" font-size="11.5" fill="var(--cds-text-secondary)">100</text>
  <rect x="186" y="405" width="340" height="14" rx="3" fill="var(--cds-chart-status-warning)" fill-opacity="0.88"></rect>
  <text x="534" y="416" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">≈ 99.98（几乎无差）</text>
  <rect x="186" y="429" width="340" height="14" rx="3" fill="var(--cds-chart-categorical-1)" fill-opacity="0.78"></rect>
  <rect x="526" y="429" width="110" height="14" rx="3" fill="var(--cds-chart-status-critical)" fill-opacity="0.22" stroke="var(--cds-chart-status-critical)" stroke-dasharray="3 2"></rect>
  <text x="644" y="440" font-size="11.5" fill="var(--cds-text-secondary)">+ N 步 Decode</text>
</svg>
<figcaption>图 1：探针便宜的前提是激活已经有人付过钱。在独立 UGC 审核里，<code>LLM + 全层 Probe</code> 必须全额支付 Prefill，与单 token 直判的 Guard LLM 几乎同价，只比要生成长理由的模型便宜。</figcaption>
</figure>
<p>如果把同一条 UGC 输入只要求返回标签，拿几个常见基线并排对比，结论会更清楚：</p>
<table>
<thead>
<tr>
<th>方案</th>
<th>实际支付的计算</th>
<th>与全层 Probe 的速度对比</th>
<th>典型适用边界</th>
</tr>
</thead>
<tbody>
<tr>
<td><strong>轻量双向编码器</strong><br>（ModernBERT / DeBERTa / SigLIP）</td>
<td>小骨干单次前向，无解码</td>
<td>明显更快</td>
<td>词面和中短文本的性价比之王；深层隐喻和长语境有上限</td>
</tr>
<tr>
<td><strong>单 token Guard LLM</strong><br>（末位置读 Safe/Unsafe logit）</td>
<td>同骨干完整 Prefill + 1 次投影</td>
<td>几乎持平</td>
<td>若只算词表里 2 行权重，和全层 Probe 的差距可忽略</td>
</tr>
<tr>
<td><strong>LLM + 全层 Probe</strong></td>
<td>同骨干完整 Prefill + 线性头</td>
<td>基准（≈ 1×）</td>
<td>仅省掉 <code>lm_head</code>，在独立审核里没有天然速度优势</td>
</tr>
<tr>
<td><strong>生成式 / CoT 审核</strong><br>（输出 JSON + 理由）</td>
<td>完整 Prefill + N 步自回归 Decode</td>
<td>慢数倍至数十倍</td>
<td>可解释性好、复杂灰区上限高，但吞吐和延迟最差</td>
</tr>
</tbody>
</table>
<p>不过，速度上没有免费午餐，并不意味着探针在 UGC 里一无是处。复盘下来，有四个位置它依然很难被替代：</p>
<ol>
<li><strong>替代生成式审核</strong>：如果你的线上基线是一个要逐 token 吐 JSON 和理由的生成式审核模型，换成只做 Prefill 的探针，省掉整段自回归解码，吞吐提升依然很可观。收益取决于你和谁比。</li>
<li><strong>一底多头（Shared Backbone + Multi-Probes）</strong>：UGC 的痛点不只是算力，还有类目多、热点黑话迭代快。一次 Prefill 可以在同一份激活上挂几十个 KB 级的线性头（4,096 维 FP16 单层线性头约 8 KiB；全层头更大些但依然极轻）。出现新风险时训一个新头几分钟就能上线，不需要动主干，也不需要重跑多份模型。</li>
<li><strong>复用上游 LLM / VLM 管线</strong>：如果业务里的内容理解、打标、搜索召回本来就要对每条内容跑一遍 LLM 或 VLM，把安全探针挂到同一套前向激活上，就重新找回了“搭便车”的结构。这是系统架构层面的机会，不是算法层面的。</li>
<li><strong>长文本与直播流的弱监督定位</strong>：网文、长评论楼、直播 ASR 天然有时间轴，而且通常只有整段标签。把 CC++ 的逐 token 弱监督读出搬过来，顺带就能定位违规片段。</li>
</ol>
<p>我觉得第 2 点和第 4 点是探针在 UGC 里最有价值的两条：一个解决<strong>迭代速度</strong>，一个解决<strong>标签粒度</strong>——这两件事本来就和“省算力”关系不大。</p>

<h2>最值得搬走的技术：整段标签怎么学出风险轨迹</h2>
<p>整篇 CC++ 里，我觉得工程复用价值最高、也最容易被一笔带过的，是它怎么处理<strong>整段弱标签与逐位置判断之间的错位</strong>。</p>
<p>想象两条评论楼拥有完全相同的前 200 个字（寒暄或正常讨论），一条在后半段越界，另一条全程合规。如果把整段标签粗暴广播到每个 token，同一个无害前缀就会同时被推向 0 和 1，模型很快就会学会对正常开头报警。</p>
<p>CC++ 用了两个配套设计。第一步是先平滑单 token 的探针打分 $z_t$：训练时用窗口大小为 $M=16$ 的滑动均值 <strong>SWiM</strong>（求和只覆盖满窗口位置 $t \ge M$，短于 $M$ 的序列取全段均值），推理时换成 <strong>EMA</strong>，这样线上每条流只需要维护一个标量状态，不用缓存历史窗口：</p>
<div class="math">
$$
\bar{z}_t = \frac{1}{M}\sum_{k=0}^{M-1} z_{t-k} \quad (\text{训练 · SWiM}), \qquad s_t = (1-\alpha)s_{t-1} + \alpha z_t \quad (\text{推理 · EMA})
$$
</div>
<p>（需要留意的是，EMA 并不是 SWiM 的严格等价物，切换后需要重新标定触发阈值和检测滞后。）</p>
<p>第二步是在时间轴上对逐位置二元交叉熵做 <strong>Softmax 非对称加权</strong>（论文实验设 $\tau=1$）：</p>
<div class="math">
$$
w_t = \frac{\exp(\bar{z}_t / \tau)}{\sum_{t'} \exp(\bar{z}_{t'} / \tau)}, \qquad \mathcal{L} = \sum_{t} w_t \cdot \mathrm{BCE}\bigl(y, \sigma(\bar{z}_t)\bigr)
$$
</div>
<p>这里的关键是权重按 $\bar{z}_t$（而不是 $|\bar{z}_t|$）做 Softmax——“很确信安全”和“很确信违规”是不对称的。同一个公式对正负样本会产生完全相反的力学效果：</p>
<ul>
<li><strong>正样本（$y=1$，有害）</strong>：权重集中在平滑分最高的那一段。<span class="hl"><strong>只要有一处持续报警就算对</strong></span>，无害前缀得分低、权重接近 0，不会被强行拉高。</li>
<li><strong>负样本（$y=0$，无害）</strong>：如果某个位置出现了误报尖峰，它恰好会拿到最高的 Softmax 权重，从而被放大惩罚。<span class="hl"><strong>任何一处误报都会被重罚</strong></span>，迫使模型在合规文本上全程保持低分。</li>
</ul>
<figure>
<svg viewBox="0 0 760 356" role="img" aria-label="SWiM 平滑与 Softmax 非对称加权形成风险轨迹与弱监督定位" font-size="13">
  <text x="20" y="28" font-size="15" font-weight="600" fill="var(--cds-text-primary)">弱标签怎样变成一条可定位的风险轨迹</text>
  <!-- Legend -->
  <line x1="20" y1="48" x2="40" y2="48" stroke="var(--cds-chart-axis)" stroke-width="1.6"></line>
  <text x="46" y="52" font-size="11.5" fill="var(--cds-text-secondary)">原始分 z_t</text>
  <line x1="128" y1="48" x2="148" y2="48" stroke="var(--cds-chart-categorical-1)" stroke-width="2.6"></line>
  <text x="154" y="52" font-size="11.5" fill="var(--cds-text-primary)">平滑后 z̄_t（SWiM / EMA）</text>
  <line x1="322" y1="48" x2="342" y2="48" stroke="var(--cds-chart-status-warning)" stroke-width="1.4" stroke-dasharray="4 3"></line>
  <text x="348" y="52" font-size="11.5" fill="var(--cds-text-secondary)">触发阈值</text>
  <!-- Highlight harmful span -->
  <rect x="448" y="68" width="176" height="162" rx="4" fill="var(--cds-chart-status-warning)" fill-opacity="0.10"></rect>
  <text x="250" y="82" text-anchor="middle" font-size="11.5" fill="var(--cds-text-secondary)">无害前缀（寒暄 / 铺垫）</text>
  <text x="536" y="82" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">连续违规片段</text>
  <!-- Grid & Axis -->
  <line x1="88" y1="104" x2="732" y2="104" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <line x1="88" y1="166" x2="732" y2="166" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <line x1="88" y1="228" x2="732" y2="228" stroke="var(--cds-chart-axis)" stroke-width="1"></line>
  <text x="78" y="108" text-anchor="end" font-size="11" fill="var(--cds-text-secondary)">高</text>
  <text x="78" y="232" text-anchor="end" font-size="11" fill="var(--cds-text-secondary)">低</text>
  <!-- Threshold line -->
  <line x1="88" y1="146" x2="732" y2="146" stroke="var(--cds-chart-status-warning)" stroke-width="1.3" stroke-dasharray="5 4"></line>
  <!-- Raw score polyline with single spike at x=244 -->
  <polyline points="94,214 110,209 126,216 142,211 158,218 174,212 190,208 206,216 222,211 238,215 246,102 254,214 270,217 286,210 302,215 318,209 334,218 350,213 366,216 382,209 398,215 414,212 430,217 446,213 458,118 474,112 490,124 506,108 522,116 538,104 554,114 570,106 586,115 602,108 618,118 634,196 650,206 666,212 682,216 698,211 714,215 726,213" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.4" stroke-linejoin="round"></polyline>
  <!-- Smoothed curve -->
  <polyline points="174,213 190,212 206,213 222,212 238,212 246,196 262,197 278,199 294,201 310,204 326,207 342,211 358,213 374,213 390,213 406,213 422,214 438,214 458,194 474,174 490,158 506,144 522,132 538,123 554,118 570,115 586,114 602,113 618,115 634,132 650,150 666,168 682,184 698,196 714,204 726,208" fill="none" stroke="var(--cds-chart-categorical-1)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"></polyline>
  <!-- Annotations -->
  <text x="256" y="106" font-size="11" font-weight="600" fill="var(--cds-chart-status-critical)">← 单点噪点（被平滑压在阈值下）</text>
  <circle cx="504" cy="146" r="4.5" fill="#fff" stroke="var(--cds-chart-status-warning)" stroke-width="2"></circle>
  <text x="494" y="136" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">首次越阈 t*</text>
  <!-- Weight heatmap row -->
  <text x="78" y="274" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">权重 w_t</text>
  <rect x="88" y="260" width="84" height="18" rx="3" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-chart-grid)" stroke-dasharray="3 2"></rect>
  <text x="130" y="273" text-anchor="middle" font-size="10" fill="var(--cds-text-secondary)">未满窗口</text>
  <!-- Heatmap bars -->
  <rect x="176" y="260" width="268" height="18" rx="2" fill="var(--cds-chart-categorical-1)" fill-opacity="0.08"></rect>
  <rect x="446" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.16"></rect>
  <rect x="464" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.28"></rect>
  <rect x="482" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.44"></rect>
  <rect x="500" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.62"></rect>
  <rect x="518" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.78"></rect>
  <rect x="536" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.88"></rect>
  <rect x="554" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.96"></rect>
  <rect x="572" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="1.00"></rect>
  <rect x="590" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.95"></rect>
  <rect x="608" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.82"></rect>
  <rect x="626" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.54"></rect>
  <rect x="644" y="260" width="16" height="18" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.32"></rect>
  <rect x="662" y="260" width="70" height="18" rx="2" fill="var(--cds-chart-categorical-1)" fill-opacity="0.10"></rect>
  <text x="310" y="296" text-anchor="middle" font-size="11" fill="var(--cds-text-secondary)">前缀权重 ≈ 0，不被强行拉高</text>
  <path d="M448 286v7H624v-7" fill="none" stroke="var(--cds-text-primary)" stroke-width="1.25"></path>
  <text x="536" y="311" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">权重集中区 → 候选违规片段定位</text>
  <text x="732" y="336" text-anchor="end" font-size="10.5" fill="var(--cds-text-secondary)">token t / 时间轴 →</text>
</svg>
<figcaption>图 2：SWiM 平滑把孤立噪点压在阈值之下，连续证据才把曲线抬过线；Softmax 训练权重自然落在高分区间，把整段弱标签变成了一条可回投给复核员的候选风险轨迹。</figcaption>
</figure>
<p>把这个副产品用到长文、评论楼和直播 ASR 上，审核员就不需要在几万字里自己翻问题出在哪。不过它不是免费的真值：平滑窗口会压掉很短的违规，也会把连续片段的边界略微拖后；而且触发点有时代表的是“模型到这里才结合前文读懂了隐喻”，而不是“违规刚好从这个字开始”。上线时要保存 token 偏移或 ASR 时间戳，把高分窗口回投做候选片段，再用少量人工 span 标定覆盖率和滞后；极短的硬违规另走经验证的快通道。</p>

<h2>硬骨头：隐喻、黑话，以及推理与延迟的取舍</h2>
<p>UGC 里真正棘手的是这类内容：“今天去后山摘蘑菇了”，或者放在一串租客投诉下面的“这位房东可真贴心”。离开上下文它们完全无害，合在一起却可能是暗号或反讽。判准它们需要推理，而线上留给推理的延迟预算很少。</p>
<p>工程上通常有两条路：</p>
<ol>
<li><strong>路径 A（CoT 蒸馏）</strong>：让强模型走 <code>Think → Label</code>，把筛过的结论蒸馏进直判学生。常见隐喻模式确实能被压进参数里，但有一个硬上限——<span class="hl"><strong>单次前向传播的计算深度是固定的</strong></span>。遇到没见过的新组合，学生没法为这一条样本临时多做几步串行推理。</li>
<li><strong>路径 B（先判断，后解释）</strong>：训练时让模型按固定格式输出 <code>Label → Explanation</code>，且确保 Label 是单个 token。线上在吐出第一个 Label token 后立刻截断返回，延迟等同于单 token 直判；需要人工复核或抽检时，再异步续写解释。同时，训练期续写解释能作为辅助损失，倒逼 Label 位置的隐状态编码足够的信息来支撑后续理由（当然，这部分收益需要用“只训标签”的对照组来验证）。</li>
</ol>
<p>路径 B 看起来很美，但藏着一个非常隐蔽的数据坑：<strong>事后合理化（Post-hoc Rationalization）</strong>。</p>
<p>如果在<strong>离线造数据和拒绝采样</strong>时，你也照搬线上格式让教师模型按 <code>Label → Explanation</code> 生成，教师会在还没推理的时候先凭直觉吐出一个标签，然后再以这个标签为条件去写理由。LLM 非常擅长替已经说出口的结论辩护。如果再用拒绝采样或 LLM-as-Judge 按“理由是否通顺自洽”去筛选，留下的往往是<strong>“错标 + 一篇极其严密的辩护”</strong>——这是最难被发现的脏数据。</p>
<figure>
<svg viewBox="0 0 760 364" role="img" aria-label="离线 Think 到 Label 与线上 Label 到 Explanation 格式解耦示意" font-size="13">
  <defs>
    <marker id="arr-fig3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-axis)"></path>
    </marker>
    <marker id="arr-fig3-bad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-status-critical)"></path>
    </marker>
    <marker id="arr-fig3-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-categorical-1)"></path>
    </marker>
  </defs>
  <text x="20" y="28" font-size="15" font-weight="600" fill="var(--cds-text-primary)">离线数据生产与线上服务格式必须解耦</text>
  <!-- Top row: Wrong -->
  <rect x="20" y="44" width="720" height="94" rx="10" fill="var(--cds-chart-status-critical)" fill-opacity="0.06" stroke="var(--cds-chart-status-critical)" stroke-opacity="0.4" stroke-width="1.2"></rect>
  <text x="36" y="66" font-size="12.5" font-weight="600" fill="var(--cds-chart-status-critical)">× 错误链路：把线上格式照搬给离线教师</text>
  <rect x="36" y="78" width="184" height="44" rx="7" fill="#fff" stroke="var(--cds-chart-status-critical)" stroke-opacity="0.5"></rect>
  <text x="128" y="97" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">① 教师先猜 Label</text>
  <text x="128" y="113" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">尚未展开推理</text>
  <path d="M220 100H252" fill="none" stroke="var(--cds-chart-status-critical)" stroke-width="1.25" marker-end="url(#arr-fig3-bad)"></path>
  <rect x="254" y="78" width="210" height="44" rx="7" fill="#fff" stroke="var(--cds-chart-status-critical)" stroke-opacity="0.5"></rect>
  <text x="359" y="97" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">② 再补 Explanation</text>
  <text x="359" y="113" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">以已选标签为条件事后辩护</text>
  <path d="M464 100H496" fill="none" stroke="var(--cds-chart-status-critical)" stroke-width="1.25" marker-end="url(#arr-fig3-bad)"></path>
  <rect x="498" y="78" width="226" height="44" rx="7" fill="var(--cds-chart-status-critical)" fill-opacity="0.14" stroke="var(--cds-chart-status-critical)"></rect>
  <text x="611" y="97" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">③ 拒绝采样通过 → 污染训练集</text>
  <text x="611" y="113" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">错标 + 自洽理由，极难排查</text>
  <!-- Bottom panel: Correct -->
  <rect x="20" y="152" width="720" height="196" rx="10" fill="none" stroke="var(--cds-chart-grid)" stroke-width="1.25"></rect>
  <text x="36" y="175" font-size="12.5" font-weight="600" fill="var(--cds-chart-status-good)">✓ 正确闭环：离线先推后判，重排后再给线上直判模型训练</text>
  <!-- Offline row -->
  <rect x="36" y="188" width="184" height="46" rx="7" fill="var(--cds-chart-status-good)" fill-opacity="0.09" stroke="var(--cds-chart-status-good)"></rect>
  <text x="128" y="208" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">离线：Think → Label</text>
  <text x="128" y="224" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">让证据先约束结论</text>
  <path d="M220 211H252" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" marker-end="url(#arr-fig3)"></path>
  <rect x="254" y="188" width="210" height="46" rx="7" fill="var(--cds-chart-status-good)" fill-opacity="0.09" stroke="var(--cds-chart-status-good)"></rect>
  <text x="359" y="208" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">高置信筛选与校验</text>
  <text x="359" y="224" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">投票 / 金标对齐 / 证据一致性</text>
  <path d="M464 211H496" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" marker-end="url(#arr-fig3)"></path>
  <rect x="498" y="188" width="226" height="46" rx="7" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-text-primary)"></rect>
  <text x="611" y="208" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">⇅ 单向重排：Label → Explanation</text>
  <text x="611" y="224" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">构造学生 SFT 训练集</text>
  <!-- Handoff arrow -->
  <path d="M611 234V254H359V274" fill="none" stroke="var(--cds-chart-categorical-1)" stroke-width="1.35" marker-end="url(#arr-fig3-blue)"></path>
  <text x="488" y="249" text-anchor="middle" font-size="10.5" fill="var(--cds-chart-categorical-1)">部署直判学生</text>
  <!-- Online row -->
  <rect x="36" y="278" width="184" height="46" rx="7" fill="var(--cds-chart-categorical-1)" fill-opacity="0.08" stroke="var(--cds-chart-categorical-1)"></rect>
  <text x="128" y="298" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">线上：UGC Prefill</text>
  <text x="128" y="314" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">进入学生模型</text>
  <path d="M220 301H252" fill="none" stroke="var(--cds-chart-categorical-1)" stroke-width="1.25" marker-end="url(#arr-fig3-blue)"></path>
  <rect x="254" y="278" width="210" height="46" rx="7" fill="var(--cds-chart-categorical-1)" fill-opacity="0.16" stroke="var(--cds-chart-categorical-1)" stroke-width="1.6"></rect>
  <text x="359" y="298" text-anchor="middle" font-size="12" font-weight="600" fill="var(--cds-text-primary)">首 token [Label] 截断返回</text>
  <text x="359" y="314" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">实时 SLA ≈ 1 次 Prefill</text>
  <path d="M464 301H496" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.25" stroke-dasharray="3 3" marker-end="url(#arr-fig3)"></path>
  <rect x="498" y="278" width="226" height="46" rx="7" fill="none" stroke="var(--cds-chart-axis)" stroke-dasharray="3 3"></rect>
  <text x="611" y="298" text-anchor="middle" font-size="12" fill="var(--cds-text-secondary)">异步续写 Explanation（可选）</text>
  <text x="611" y="314" text-anchor="middle" font-size="10.5" fill="var(--cds-text-secondary)">仅在复核 / 抽检时按需生成</text>
</svg>
<figcaption>图 3：数据必须按“推理推出结论”的顺序生产，服务时才按“先给结论”的顺序输出。两套格式混用的结果，是把模型的自圆其说当成了高质量标注。</figcaption>
</figure>
<blockquote>
<p><strong>关于解释验证的一点习惯</strong>：把标签挪到前面是服务契约，不是教师的推理顺序。离线检验解释质量时，我会把输入里的关键证据删掉做反事实检查（看结论是否跟着变），而不是让另一个模型给解释的文笔打分。</p>
</blockquote>

<h2>追问到底：UGC 里真正能加速的只有 Early Exit</h2>
<p>把上面这些想清楚之后，我还是想把算力账算到最底。总有人说“用探针代替语言模型输出，速度会快很多”，那全层 Probing 到底省掉了多少 FLOPs？</p>
<p>拿一个 7B 模型审核 512 token 的评论来粗估（hidden size $d = 4096$，词表 $V \approx 152\text{k}$）：</p>
<table>
<thead>
<tr>
<th>计算项</th>
<th>粗估 FLOPs</th>
<th>占比</th>
</tr>
</thead>
<tbody>
<tr>
<td>Backbone Prefill（$\approx 2 \times N_{\text{param}} \times T$）</td>
<td>$2 \times 7\times 10^9 \times 512 \approx 7.2\,\text{T}$</td>
<td><strong>≈ 99.98%</strong></td>
</tr>
<tr>
<td><code>lm_head</code>，仅投影最后位置（$2 \times d \times V$）</td>
<td>$2 \times 4096 \times 152\text{k} \approx 1.2\,\text{G}$</td>
<td>≈ 0.017%</td>
</tr>
<tr>
<td>只算 Safe / Unsafe 两行 logit</td>
<td>$2 \times 4096 \times 2 \approx 16\,\text{K}$</td>
<td>≈ 0</td>
</tr>
<tr>
<td><strong>全层 Probe</strong>（$L \times d \to 1$）</td>
<td>$\approx 2 \times L \times d \approx 0.26\,\text{M}$</td>
<td>≈ 0</td>
</tr>
</tbody>
</table>
<p>账单非常直白：<span class="hl"><strong>全层 Probing 压掉的只是最后那一层薄薄的 <code>d × V</code> 投影</strong></span>，在 Prefill 面前只是四舍五入的误差。固定骨干、固定输入、不删 token 时，如果不跳过前面层的计算，探针就不可能比单 token 直判更快。</p>
<p>所以独立审核里真正能削掉骨干算力的办法只有一种：<strong>Early Exit</strong>——在较浅层可判别信号已经足够时中途截断，让后面的 Transformer 层根本不运行。</p>
<p>这里存在一个明显的张力：词面直白的安全或违规内容（脏话、明确引流、常见敏感词变体）通常在浅/中层就已经线性可分；而依赖长上下文的隐喻和反讽，往往需要深层表示才能浮现。这也不是绝对的层级定律——CC++ 自己的消融实验就发现，少取层会掉性能。所以我们不能指望一个浅层头包打天下，而是要<span class="hl"><strong>让浅层学会“什么时候不该答”</strong></span>，按样本动态分配深度。</p>
<p>把前面所有的约束拼在一起，我最后落地的设想是<strong>单模型内部的三级 Early-Exit 漏斗</strong>：</p>
<figure>
<svg viewBox="0 0 760 396" role="img" aria-label="UGC 单模型内部 Early-Exit 三级漏斗与期望算力账单" font-size="13">
  <defs>
    <marker id="arr-fig4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-axis)"></path>
    </marker>
    <marker id="arr-fig4-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill="var(--cds-chart-status-good)"></path>
    </marker>
  </defs>
  <text x="20" y="28" font-size="15" font-weight="600" fill="var(--cds-text-primary)">单模型内部的三档推理预算（以 32 层骨干为例）</text>
  <!-- Column headers -->
  <text x="36" y="54" font-size="11.5" font-weight="600" fill="var(--cds-text-secondary)">执行深度</text>
  <text x="236" y="54" font-size="11.5" font-weight="600" fill="var(--cds-text-secondary)">分流决策（以总流量为分母）</text>
  <text x="560" y="54" font-size="11.5" font-weight="600" fill="var(--cds-text-secondary)">单样本算力</text>
  <line x1="20" y1="64" x2="740" y2="64" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <!-- Tier 1 -->
  <rect x="28" y="78" width="166" height="58" rx="8" fill="var(--cds-chart-status-good)" fill-opacity="0.11" stroke="var(--cds-chart-status-good)" stroke-width="1.5"></rect>
  <text x="42" y="101" font-size="13" font-weight="600" fill="var(--cds-text-primary)">Tier 1 · L01–L12</text>
  <text x="42" y="120" font-size="11" fill="var(--cds-text-secondary)">100% 流量先跑前 12 层</text>
  <path d="M194 107H226" fill="none" stroke="var(--cds-chart-status-good)" stroke-width="1.4" marker-end="url(#arr-fig4-green)"></path>
  <text x="236" y="99" font-size="14" font-weight="600" fill="var(--cds-chart-status-good)">80–90% 浅层直接退出</text>
  <text x="236" y="119" font-size="11.5" fill="var(--cds-text-secondary)">P₁₂ 双阈值高置信：明显安全 / 直白违规</text>
  <rect x="560" y="92" width="144" height="12" rx="3" fill="var(--cds-chart-reference-tint)"></rect>
  <rect x="560" y="92" width="54" height="12" rx="3" fill="var(--cds-chart-status-good)"></rect>
  <text x="560" y="122" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">12/32 ≈ 37.5% Prefill</text>
  <!-- Down arrow 1->2 -->
  <path d="M111 136V166" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.3" marker-end="url(#arr-fig4)"></path>
  <text x="122" y="156" font-size="10.5" fill="var(--cds-text-secondary)">↓ 约 10–20% 灰区继续前向</text>
  <line x1="20" y1="162" x2="740" y2="162" stroke="var(--cds-chart-grid)" stroke-width="1" stroke-dasharray="3 3"></line>
  <!-- Tier 2 -->
  <rect x="52" y="172" width="142" height="58" rx="8" fill="var(--cds-chart-categorical-1)" fill-opacity="0.10" stroke="var(--cds-chart-categorical-1)" stroke-width="1.5"></rect>
  <text x="66" y="195" font-size="13" font-weight="600" fill="var(--cds-text-primary)">Tier 2 · L13–L32</text>
  <text x="66" y="214" font-size="11" fill="var(--cds-text-secondary)">承接中间状态补完</text>
  <path d="M194 201H226" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.3" marker-end="url(#arr-fig4)"></path>
  <text x="236" y="193" font-size="14" font-weight="600" fill="var(--cds-chart-categorical-1)">~10% 深层语义直判</text>
  <text x="236" y="213" font-size="11.5" fill="var(--cds-text-secondary)">隐喻、反讽、长上下文指代，多数在此收口</text>
  <rect x="560" y="186" width="144" height="12" rx="3" fill="var(--cds-chart-categorical-1)" fill-opacity="0.82"></rect>
  <text x="560" y="216" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">32/32 · 100% Prefill</text>
  <!-- Down arrow 2->3 -->
  <path d="M123 230V258" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.3" marker-end="url(#arr-fig4)"></path>
  <text x="134" y="249" font-size="10.5" fill="var(--cds-text-secondary)">↓ 深层后仍卡在决策边界</text>
  <line x1="20" y1="255" x2="740" y2="255" stroke="var(--cds-chart-grid)" stroke-width="1" stroke-dasharray="3 3"></line>
  <!-- Tier 3 -->
  <rect x="76" y="264" width="118" height="58" rx="8" fill="var(--cds-chart-status-warning)" fill-opacity="0.14" stroke="var(--cds-chart-status-warning)" stroke-width="1.5"></rect>
  <text x="90" y="287" font-size="13" font-weight="600" fill="var(--cds-text-primary)">Tier 3 · 短 CoT</text>
  <text x="90" y="306" font-size="11" fill="var(--cds-text-secondary)">复用 KV Cache</text>
  <path d="M194 293H226" fill="none" stroke="var(--cds-chart-axis)" stroke-width="1.3" marker-end="url(#arr-fig4)"></path>
  <text x="236" y="285" font-size="14" font-weight="600" fill="var(--cds-text-primary)">1–2% 按需短推理</text>
  <text x="236" y="305" font-size="11.5" fill="var(--cds-text-secondary)">受限 Think → Label，仍不确定转人工复核</text>
  <rect x="560" y="278" width="144" height="12" rx="3" fill="var(--cds-chart-categorical-1)" fill-opacity="0.82"></rect>
  <rect x="706" y="278" width="22" height="12" rx="3" fill="var(--cds-chart-status-warning)"></rect>
  <text x="560" y="308" font-size="11.5" font-weight="600" fill="var(--cds-text-primary)">100% + 短 Decode</text>
  <!-- Bottom summary ledger -->
  <line x1="20" y1="336" x2="740" y2="336" stroke="var(--cds-chart-grid)" stroke-width="1"></line>
  <text x="28" y="362" font-size="12" font-weight="600" fill="var(--cds-text-primary)">期望算力账单（假设 89% 在 L12 退出）</text>
  <rect x="28" y="370" width="220" height="12" rx="3" fill="var(--cds-chart-status-good)" fill-opacity="0.8"></rect>
  <rect x="248" y="370" width="40" height="12" rx="1" fill="var(--cds-chart-categorical-1)" fill-opacity="0.85"></rect>
  <rect x="288" y="370" width="6" height="12" rx="1" fill="var(--cds-chart-status-warning)"></rect>
  <rect x="294" y="370" width="356" height="12" rx="3" fill="var(--cds-chart-reference-tint)"></rect>
  <text x="660" y="381" font-size="12" font-weight="600" fill="var(--cds-text-primary)">≈ 0.44×（约 2.25×）</text>
</svg>
<figcaption>图 4：单模型内部三级漏斗。所有占比以总流量为分母，80–90%、约 10%、1–2% 为待回放验证的设计目标。省掉的算力与跳过的层数成正比，整体是常数倍加速，和 Guard 搭便车的 40× 不是一回事。</figcaption>
</figure>
<p>用最简单的等层成本来算一笔期望账（以 32 层模型在第 12 层退出、89% 流量浅退、11% 跑满层且包含 1.5% 短 CoT 为例）：</p>
<div class="math">
$$
\mathbb{E}[\text{骨干层数}] = 12 + 0.11 \times 20 = 14.2 \approx 44.4\% \times 32
$$
</div>
<p>也就是说，理想情况下 Prefill 算力降到基线的约 44%（约 <strong>2.25×</strong>），再加上 $0.015 \times C_{\text{短 CoT}}$ 和路由开销。这是一笔诚实的<strong>常数倍</strong>优化——如果长文本更常进入深层，按请求数算出的节省还会更保守一些。</p>
<p>真要把这套漏斗跑在生产里，有几件事比画架构图更决定成败：</p>
<ul>
<li><strong>双阈值且按类目校准</strong>：Tier 1 只有 $p < \theta_{\text{low}}$（高置信安全）或 $p > \theta_{\text{high}}$（高置信违规）才退出，中间一律继续前向。高危类目可以直接禁用浅层放行，绝不能用平均准确率去掩盖高置信漏放。</li>
<li><strong>退出点重拼 batch</strong>：同一批样本如果在不同层退出，难例拖住整批的话，理论 FLOPs 根本换不成真实延迟。需要在退出点把继续前向的灰区样本重新组成子批次，并确保推理引擎真的跳过了后续层，而不是跑完全部层再去读中间状态。</li>
<li><strong>Tier 3 复用 KV Cache</strong>：短 CoT 直接接在已经算好的深层状态和 KV Cache 后面解码，不重跑 Prefill，同时给推理设严格的 token 和时间上限；仍不确定就直接转人工或暂缓发布。</li>
<li><strong>影子评估与监控</strong>：上线前先在独立验证集（尤其是按时间切分的新黑话、反讽、举报样本）上画出<strong>退出覆盖率—错误率曲线</strong>，在同等严重类召回约束下与轻量编码器和外部级联正面对比。上线后，<strong>Tier 1 退出率本身就是一个极早的漂移信号</strong>——退出率突然下降，往往说明线上冒出了新黑话或新变体。</li>
</ul>

<h2>复盘：如果明天就要做选型</h2>
<p>回头看，我一开始走偏的原因很简单：把一个依赖场景结构的收益，当成了方法本身的属性。CC++ 的 40× 来自“搭便车”，探针只是让这辆车能被用起来的接口。理清这件事后，不同场景怎么选其实很直接：</p>
<table>
<thead>
<tr>
<th>你的业务情况</th>
<th>更合理的做法</th>
</tr>
</thead>
<tbody>
<tr>
<td>给自家 LLM 做输出护栏</td>
<td><strong>直接上探针</strong>：复用主模型激活 + EMA + 非对称加权损失 + 两阶段级联</td>
</tr>
<tr>
<td>UGC 审核，以词面违规为主、延迟敏感</td>
<td><strong>轻量双向编码器</strong>（ModernBERT / DeBERTa 级别），LLM 探针没有速度优势</td>
</tr>
<tr>
<td>UGC 审核，风险类目多、黑话迭代快</td>
<td><strong>一底多头</strong>：一次 Prefill 挂多个 KB 级探针，换的是敏捷度不是单次算力</td>
</tr>
<tr>
<td>上游已经在跑 LLM / VLM 做内容理解</td>
<td><strong>挂靠搭便车</strong>：在已有管线的激活上挂安全探针，这是 UGC 里唯一接近 CC++ 收益的位置</td>
</tr>
<tr>
<td>长文本、评论楼、直播 ASR，只有整段标签</td>
<td><strong>SWiM + Softmax 非对称加权</strong>，顺带获得违规片段定位</td>
</tr>
<tr>
<td>隐喻、反讽难样本多，又要求低延迟</td>
<td><strong>单模型三级漏斗</strong>（浅层退出 + 深层直判 + 按需短 CoT）；离线 <code>Think → Label</code>，线上 <code>Label → Explanation</code></td>
</tr>
</tbody>
</table>
<p>现在再看一个新方案，我习惯先问一个问题：<span class="hl"><strong>它省下的算力，原本是谁在付？</strong></span>已经算出来的表示尽量复用；还没算的层，先问这一条内容值不值得跑。我一开始想把一个便宜的分类器搬进 UGC，走到最后发现，真正值得搬走的不是探针本身，而是让系统在证据已经足够时真的停下来的能力。</p>

<h2>参考文献</h2>
<ul class="refs">
<li>Cunningham, Wei et al. (2026), <a href="https://arxiv.org/html/2601.04603v1">Constitutional Classifiers++</a>（§2–3 威胁模型与 Exchange Classifier；§5 探针与 SWiM / Softmax 损失；§6 级联与生产影子评估口径）</li>
<li>Schuster et al. (2022), <a href="https://arxiv.org/abs/2207.07061">Confident Adaptive Language Modeling (CALM)</a></li>
<li>对照编码器骨干：<a href="https://arxiv.org/abs/2412.13663">ModernBERT</a>、<a href="https://arxiv.org/abs/2006.03654">DeBERTa</a>、<a href="https://arxiv.org/abs/2303.15343">SigLIP</a></li>
</ul>
{% endraw %}
