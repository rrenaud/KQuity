import base64
S='/tmp/claude-0/s/583814689878/scratchpad/mg/'
img={k:base64.b64encode(open(S+k+'.png','rb').read()).decode() for k in ['f0_toy','f1_games','f2_scale','f3_drift']}
def fig(k,cap): return f'<figure><img src="data:image/png;base64,{img[k]}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'
html=f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Win probability as a martingale</title>
<meta name="claude:search" content="An explainer on why a calibrated in-game win probability must be a martingale, with the math of quadratic variation and drift, and measurements on Killer Queen arcade games comparing HiveMind's built-in win probability with the cb54 CatBoost model. Scientific-plate layout with charts of sample games, variance versus sampling interval and drift.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0f1217);--ink:light-dark(#10131a,#e8e9ec);--mu:light-dark(#555b66,#9aa0aa);--red:light-dark(#c1121f,#ff6b6b);--blue:light-dark(#0b4f8a,#6fb0ff);--rule:light-dark(#e3e5e8,#2a2f38);--box:light-dark(#f5f6f8,#171b22)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Literata,Georgia,serif;overflow-x:clip}}
main{{max-width:1080px;margin:auto;padding:28px 20px 80px}}
h1{{font-size:clamp(32px,5vw,50px);line-height:1.05;font-weight:600;margin:.2em 0 .3em}}
h2{{font-size:27px;line-height:1.15;font-weight:600;margin:2.2em 0 .5em;border-top:1px solid var(--rule);padding-top:1em}}
h3{{font-size:19px;margin:1.6em 0 .3em}}
p,li{{max-width:70ch}}
.lede{{font-size:20px;color:var(--ink)}}
.nav{{display:flex;gap:6px 18px;flex-wrap:wrap;font-size:15px;margin:10px 0 24px}}.nav a{{color:var(--blue)}}
.k{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:24px 0}}
.k div{{background:var(--box);padding:14px 16px}}.k b{{display:block;font-size:34px;line-height:1.1}}.k span{{font-size:14px;color:var(--mu)}}
.r{{color:var(--red)}}.b{{color:var(--blue)}}
figure{{margin:22px 0}}figure img{{width:100%;max-width:980px;background:#fff;display:block}}
figcaption{{font-size:14px;color:var(--mu);margin-top:6px;max-width:80ch}}
.eq{{background:var(--box);padding:12px 16px;font-size:18px;overflow-x:auto;max-width:70ch}}
table{{border-collapse:collapse;font-size:15px;margin:14px 0}}td,th{{padding:6px 12px;border-bottom:1px solid var(--rule);text-align:right}}td:first-child,th:first-child{{text-align:left}}
.scroll{{overflow-x:auto}}
.bar{{display:grid;grid-template-columns:9em 1fr 4.5em;gap:8px;align-items:center;font-size:15px;margin:4px 0;max-width:640px}}
.bar i{{display:block;height:14px;background:var(--red)}}
.note{{font-size:15px;color:var(--mu)}}
</style></head><body><main>
<h1>Why HiveMind's win-probability line jitters, and cb54's doesn't</h1>
<p class="lede">A win probability that is right must be a <b>martingale</b>: the best guess of where it will be later is where it is now. Measured on 3,861 stream games scored by both models, cb54 nearly passes that test. HiveMind's line does not. About a sixth of every HiveMind move is taken back within a few seconds. Gate tags and berry carries account for most of that.</p>
<div class="k">
<div><b class="b">1.05</b><span>cb54 roughness ratio R (1 = martingale), per event</span></div>
<div><b class="r">1.34</b><span>HiveMind R on the same games and the same moments</span></div>
<div><b class="r">17%</b><span>share of each HiveMind move given back (cb54: 5%)</span></div>
<div><b>0.565 vs 0.570</b><span>log loss, cb54 vs HiveMind: jitter costs little accuracy</span></div>
</div>
<nav class="nav"><a href="#math">The math</a><a href="#intuition">Intuition</a><a href="#empirics">KQ data</a><a href="#where">Where the jitter comes from</a><a href="#caveats">Caveats</a></nav>

{fig('f1_games','Two stream games, HiveMind (red) and cb54 (blue), on the same clock (seconds since gamestart). HiveMind\'s path is busier: many small spikes that come straight back. The step at the end of each path is the jump to the outcome. Games picked at the 60th and 85th percentile of how much rougher HiveMind is than cb54.')}

<h2 id="math">The math: three facts about a calibrated probability</h2>
<p>Let p<sub>t</sub> = P(blue wins | everything seen up to event t), and Y ∈ {{0,1}} the outcome. If p<sub>t</sub> really is that conditional probability, three things follow with no modelling assumptions.</p>
<h3>1. No predictable drift</h3>
<div class="eq">E[p<sub>t+1</sub> | p<sub>t</sub>, history] = p<sub>t</sub></div>
<p>This is the tower property: today's expectation of tomorrow's expectation of Y is today's expectation of Y. If you could predict that the line will move up, you should already have moved it up. Any predictable movement is free information the model left on the table.</p>
<h3>2. The total squared movement is fixed in advance</h3>
<p>Martingale increments are uncorrelated (each is unpredictable from everything before it), so variances add along the path:</p>
<div class="eq">E[ Σ<sub>t</sub> (Δp<sub>t</sub>)² ] = E[(Y − p<sub>0</sub>)²] = p<sub>0</sub>(1 − p<sub>0</sub>)</div>
<p>A game that starts at 50% must accumulate, on average, exactly 0.25 of squared movement by the time it ends at 0 or 1. It doesn't matter how many events there are or how they're spaced. It's a budget. A model can spend it in many small steps or a few big ones, but the total is set by p<sub>0</sub>. That gives the test statistic</p>
<div class="eq">R = Σ<sub>games</sub> Σ<sub>t</sub> (Δp<sub>t</sub>)² / Σ<sub>games</sub> p<sub>0</sub>(1 − p<sub>0</sub>)</div>
<p>(the last step is the jump from the final prediction to the outcome). For a martingale, R ≈ 1. R &gt; 1 means the model moves more than the information arriving justifies. R &lt; 1 means it is sluggish and saves its movement for the final jump to 0 or 1.</p>
<h3>3. The budget doesn't depend on how often you look</h3>
<p>Fact 2 holds for any sampling of the path: every event, every second or every 20 s. Coarsening a martingale only adds up steps whose cross terms average to zero. So R measured at different sampling intervals is <em>flat</em> for a martingale. This is the variance-ratio test from finance, and it's the sharpest diagnostic here, because noise breaks it in a characteristic way.</p>

<h2 id="intuition">Intuition: what jitter is, mechanically</h2>
<p>Write the model's output as truth plus error: p̂<sub>t</sub> = p<sub>t</sub> + ε<sub>t</sub>. If the error is short-lived (it appears at one event and is gone a few seconds later), then each step picks up the error's change as well:</p>
<div class="eq">Δp̂ = Δp + (ε<sub>t+1</sub> − ε<sub>t</sub>) &nbsp;⇒&nbsp; E Σ(Δp̂)² ≈ p<sub>0</sub>(1−p<sub>0</sub>) + 2σ²·(number of independent wobbles)</div>
<p>Three signatures follow, and each one shows up in the data:</p>
<ul>
<li><b>R &gt; 1 at fine sampling, falling toward 1 as you sample less often.</b> Over a long interval the wobbles cancel, while the real moves (kills, snail, berries) still count in full.</li>
<li><b>Negative autocorrelation of steps.</b> An overshoot is followed by a correction, so Δp<sub>t</sub> predicts the opposite sign over the next few seconds.</li>
<li><b>Mean reversion toward 50%.</b> Noise near the middle overshoots in both directions and gets pulled back, so E[Δp | p] is positive below 0.5 and negative above.</li>
</ul>
{fig('f0_toy','Simulated, not KQ data: a martingale (blue) and the same path with short-lived noise added (red). Both end in the same place and are equally right on average, but the red path has much more squared movement and its small moves are mostly fake.')}
<p>A useful way to feel it: <b>a martingale line moves only when something happened that changes who will win, and it never moves back for free.</b> If you watch a stream and see the line spike on a gate tag and then drift back without anything else happening, that spike was noise. The model was wrong at one of those two moments.</p>
<p>Also note what R does <em>not</em> measure. A model that ignores everything and jumps to 0 or 1 at the end also has R = 1, as does a constant 50%. Smoothing (an EMA) pushes R down without making the model more accurate, because splitting one jump into several smaller ones shrinks its squared size. R is a test of <em>coherence over time</em>, not of skill. Read it next to log loss.</p>

<h2 id="empirics">The KQ data</h2>
<p>Setup: the 4,036 games in <code>kq_stream_highlights/cache/game_events</code> carry HiveMind's <code>win_probability</code> on every event. 3,861 of them are in the quality-filtered pool, so cb54 (<code>models/catboost_berryfix</code>) scores them from the packed games. Both clocks start at <code>gamestart</code> and are cut at 6 s (the codec starts predicting about 5 s in). After the cut, both models have a prediction at the same events, about 166 steps per game, so the comparison is like for like.</p>
<h3>Roughness ratio by sampling interval</h3>
{fig('f2_scale','R (with 95% game-bootstrap band) when the path is sampled every event, then every 1, 2, 5, 10 and 20 s. cb54 is about flat near 1, as a martingale should be. HiveMind starts at 1.34 and falls to 1.03: excess roughness that cancels on coarser sampling is short-lived noise, not information.')}
<p>HiveMind's curve is the noise signature from the section above. Its 0.3 of excess R, about 0.075 of squared movement per game, cancels within about 20 s. Spread over about 166 steps, that is a wobble of roughly 1.5 to 4 percentage points around its own longer-run line. The low end assumes each event's error is fresh; the high end assumes it persists for a few events. cb54 dips slightly below 1 at 5 to 20 s (0.96 to 0.97), which means it is very slightly sluggish rather than jittery.</p>
<h3>Drift by level</h3>
{fig('f3_drift','Mean next step (percentage points) as a function of the current p, per event. HiveMind is pulled toward 50% from both sides, by up to 0.19 pp per event. Over about 166 events that adds up. cb54 has a much smaller version of the same S, within ±0.09 pp.')}
<h3>Give-back</h3>
<p>Regress the change over the next H seconds on the current step (weighting by squared step size). A martingale gives 0.</p>
<div class="scroll"><table>
<tr><th>Horizon</th><th>cb54</th><th>HiveMind</th></tr>
<tr><td>3 s</td><td>−0.06</td><td>−0.16</td></tr>
<tr><td>10 s</td><td>−0.05</td><td>−0.17</td></tr>
<tr><td>30 s</td><td>−0.03</td><td>−0.17</td></tr>
</table></div>
<p>HiveMind takes back about 17% of each move within 3 s, and the reversal does not fade. That's a level error that gets corrected, not slow information. cb54's small give-back shrinks with horizon. Lag-1 step correlation is −0.049 for HiveMind and −0.038 for cb54.</p>
<h3>Jumps, not diffusion</h3>
<p>KQ win probability is a <em>jump</em> process. For cb54, step kurtosis is about 50 (Gaussian: 3), and the largest 1% of steps carry 40% of the whole quadratic-variation budget. Those are mostly queen kills, snail progress and the final berry and gate fights. So the right picture is a line that sits mostly still, with occasional cliffs, not a random walk. When the line twitches on routine events, that is usually the model, not the game.</p>
<h3>Accuracy</h3>
<p>Sampled every second on the same games: log loss 0.565 for cb54 and 0.570 for HiveMind; Brier 0.193 vs 0.195. Both are well calibrated in the middle. The jitter costs a little accuracy, but mostly it costs <em>trust</em>: viewers see a line that reacts to the wrong things.</p>

<h2 id="where">Where HiveMind's jitter comes from</h2>
<p>Share of HiveMind's squared movement by the event that caused it, and how much of that event's move is given back within 10 s (the give-back regression from above, by event type):</p>
<div class="scroll"><table>
<tr><th>Event</th><th>Share of ΣΔp²</th><th>Given back in 10 s</th></tr>
<tr><td>playerKill</td><td>45%</td><td>none (+3%)</td></tr>
<tr><td>berryDeposit</td><td>15%</td><td>18%</td></tr>
<tr><td>blessMaiden (gate tag)</td><td>14%</td><td class="r">47%</td></tr>
<tr><td>useMaiden (warrior up / speed)</td><td>11%</td><td class="r">34%</td></tr>
<tr><td>carryFood (berry pickup)</td><td>10%</td><td class="r">45%</td></tr>
<tr><td>getOnSnail</td><td>1%</td><td class="r">47%</td></tr>
<tr><td>getOffSnail</td><td>1%</td><td>16%</td></tr>
</table></div>
<p>Kills are handled fine: the moves are large, real and they stick. The trouble is in <b>state-flip events that are often undone</b>: a gate tag that gets re-tagged, a berry pickup that gets dropped or eaten, a snail mount that gets dismounted. HiveMind seems to price these at near full value. In fact, 30 to 50% of that value usually evaporates within seconds, because the game state they create is contested. cb54 learned from about 200k games how often a tagged gate stays tagged and how often a carried berry reaches the hive, so it prices these events at expected value from the start. HiveMind also spends 14.5% of its budget in the first 6 s (the opening rush), before cb54 even predicts.</p>
<p>So the one-line explanation: <b>a model that reacts to "what just happened" instead of "what this changes about the expected outcome" overreacts to reversible events.</b> The martingale tests are how you catch it without needing to know which events are reversible.</p>

<h2 id="caveats">Caveats</h2>
<ul>
<li><b>cb54 has seen most of these games in training.</b> 3,454 of the 3,861 are in its top-200k training pool. On the 407 it never saw, R is 0.87 for cb54 and 1.07 for HiveMind: both are lower on that lower-quality tail, and the 0.2 gap is about the same. On the tournament holdouts, which neither model trained on, cb54's R is 1.05 to 1.09. HiveMind's training set is unknown.</li>
<li>R ≈ 1 is necessary, not sufficient. Pair it with log loss, and with the drift and give-back tests.</li>
<li>Steps are per event. Tests on a seconds grid use the last value at each tick.</li>
<li>No per-player data is used.</li>
</ul>
<p class="note">Sources: <code>martingale_analysis/</code> in KQuity (the earlier notebook used a LightGBM stand-in, R 1.06 vs HiveMind 1.47 with HiveMind including its opening seconds). Numbers here come from rescoring with <code>models/catboost_berryfix/model.cbm</code>, 2026-12-19.</p>
</main></body></html>'''
open('/home/user/KQuity/martingale_analysis/explainer/index.html','w').write(html)
