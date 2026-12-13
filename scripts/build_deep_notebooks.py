"""Author the three algorithm lessons; embedded implementations match package source.

Normal users run the committed notebooks. Maintainers can regenerate these three
notebooks after editing this script; execution outputs will then need regeneration.
"""
from pathlib import Path
import inspect
import nbformat as nbf
from llm_tuning import optimizers, tpe, search

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''from pathlib import Path
import os, json, math
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from llm_tuning.utils import atomic_json
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
OUT = Path(os.environ.get("LLM_TUNING_NOTEBOOK_OUTPUT", str(ROOT / "notebook_output"))) / "FOLDER"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
plt.rcParams.update({"figure.figsize": (9,4), "axes.spines.top": False,
                    "axes.spines.right": False, "font.size": 10})
print("Python numerical environment:", torch.__version__, np.__version__)
'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def implementation(symbol):
    cell = code(inspect.getsource(symbol))
    cell.metadata['source_symbol'] = symbol.__module__ + ':' + symbol.__name__
    return cell


def write(name, cells):
    n = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name':'python3','display_name':'Python 3','language':'python'},
        'language_info': {'name':'python','version':'3.12'}})
    nbf.write(n, ROOT/'notebooks'/name)


def optimizers_notebook():
    return [
md(r'''# 5 · From gradients to AdamW: derive, implement, inspect

**Question:** what actually happens between `loss.backward()` and `optimizer.step()`?

We will derive a gradient, implement six update rules, inspect moment estimates, expose the difference between L2 regularization and decoupled weight decay, and train the same tiny language model with our own AdamW. The notebook contains the implementations, not just calls to PyTorch optimizers. PyTorch is used as an independent numerical reference and as the tensor/autodiff engine.

**Prerequisites:** vectors, partial derivatives, and basic NumPy. Each section has an executable check. Run from the project environment with `pip install -e ".[learn,dev]"`. No earlier notebook needs to have run. Symbols copied from the package are checked for source consistency by the test suite.

**Learning order:** gradient/chain rule → SGD → momentum → AdaGrad → RMSProp → Adam → AdamW → training integration. Read notebook 06 afterward to understand the outer hyperparameter-search loop.'''),
code(SETUP.replace('FOLDER','05-optimizers')),
md(r'''## 1. What gradient does an optimizer receive?

For class logits $z$, $p_j=\exp(z_j)/\sum_k\exp(z_k)$ and $L=-\log p_y$. Differentiating gives

$$\frac{\partial L}{\partial z_j}=p_j-\mathbf 1[j=y].$$

For a mean loss over $N$ examples, divide by $N$. For a linear layer $Z=XW$, the chain rule gives $\nabla_W L=X^T\nabla_ZL$. Backpropagation computes gradients through the model; the optimizer then chooses how to use those gradients. They are separate algorithms.

Subtracting each row's maximum before exponentiating leaves softmax unchanged and avoids overflow. A central finite difference, $(f(\theta+h)-f(\theta-h))/(2h)$, provides an independent small-scale gradient check.'''),
implementation(optimizers.softmax_cross_entropy),
implementation(optimizers.finite_difference),
code('''X=np.array([[1.,-.5],[.2,1.],[-.7,.3]])
W=np.array([[.2,-.4,.1],[.3,.5,-.2]])
y=np.array([0,2,1])
loss,dZ=softmax_cross_entropy(X@W,y)
dW=X.T@dZ
numeric=finite_difference(lambda w:softmax_cross_entropy(X@w,y)[0],W)
wt=torch.tensor(W,requires_grad=True,dtype=torch.float64)
reference_loss=torch.nn.functional.cross_entropy(torch.tensor(X)@wt,torch.tensor(y))
reference_loss.backward()
np.testing.assert_allclose(dW,numeric,atol=1e-9)
np.testing.assert_allclose(dW,wt.grad.numpy(),atol=1e-14)
print("Loss:",loss,"| max finite-difference error:",np.max(np.abs(dW-numeric)))
'''),
md(r'''## 2. Gradient descent and stochastic gradient descent

$$\theta_{t+1}=\theta_t-\eta g_t.$$

The update is identical for GD and SGD; the difference is whether $g_t$ comes from the full dataset or a sampled minibatch. On the scalar quadratic $L=\tfrac12a\theta^2$, the recurrence is $\theta_{t+1}=(1-\eta a)\theta_t$, so stability requires $0<\eta<2/a$.

On a narrow multidimensional valley, a rate safe for the steep direction can be slow for the flat direction. This is a concrete reason to study momentum and adaptive coordinate scaling.'''),
code('''def sgd_step(theta,gradient,lr):
    return theta-lr*gradient

a=20.
for lr in [.03,.12]:
    theta=1.
    trajectory=[theta]
    for _ in range(15):
        theta=sgd_step(theta,a*theta,lr)
        trajectory.append(theta)
    plt.plot(trajectory,marker=".",label=f"lr={lr}")
plt.axhline(0,color="gray",lw=.5);plt.xlabel("Update");plt.ylabel("Parameter")
plt.title("A quadratic: stable versus unstable step size");plt.legend();plt.show()
'''),
md(r'''## 3. Momentum: remember a direction

We use the common optimizer convention $v_t=\mu v_{t-1}+g_t$, followed by $\theta_{t+1}=\theta_t-\eta v_t$. Persistent gradients reinforce each other; alternating directions partly cancel.

Some texts use an EMA, $v_t=\mu v_{t-1}+(1-\mu)g_t$. That differs by a scale factor and therefore changes the effective learning rate. Our momentum implementation matches PyTorch SGD with zero dampening and no Nesterov acceleration.'''),
code('''def momentum_step(theta,gradient,velocity,lr,mu=.9):
    velocity=mu*velocity+gradient
    return theta-lr*velocity,velocity

theta=np.array([1.,-1.]);velocity=np.zeros(2)
for gradient in [np.array([1.,1.]),np.array([1.,-1.]),np.array([1.,1.])]:
    theta,velocity=momentum_step(theta,gradient,velocity,.1)
    print("gradient",gradient,"velocity",np.round(velocity,3),"weights",np.round(theta,3))
'''),
md(r'''## 4. AdaGrad and RMSProp: scale by gradient history

AdaGrad accumulates $s_t=s_{t-1}+g_t^2$, then divides the gradient elementwise by $\sqrt{s_t}+\epsilon$. Frequently large-gradient coordinates get smaller effective rates. The accumulator never decreases, which can make later learning very slow.

RMSProp replaces the cumulative sum with an exponentially decaying average:

$$s_t=\rho s_{t-1}+(1-\rho)g_t^2,\qquad
\theta_{t+1}=\theta_t-\eta\frac{g_t}{\sqrt{s_t}+\epsilon}.$$

The second moment is an average of **squared gradients**, not their variance: it does not subtract the squared mean. Epsilon placement matters when matching implementations; here it is outside the square root.'''),
code('''def adagrad_step(theta,gradient,accumulator,lr,eps=1e-8):
    accumulator=accumulator+gradient**2
    return theta-lr*gradient/(np.sqrt(accumulator)+eps),accumulator

def rmsprop_step(theta,gradient,second_moment,lr,rho=.99,eps=1e-8):
    second_moment=rho*second_moment+(1-rho)*gradient**2
    return theta-lr*gradient/(np.sqrt(second_moment)+eps),second_moment

gradients=np.r_[np.full(30,2.),np.full(50,.2)]
acc=ema=0.;ada_rates=[];rms_rates=[]
for g in gradients:
    _,acc=adagrad_step(0.,g,acc,.01)
    _,ema=rmsprop_step(0.,g,ema,.01,rho=.9)
    ada_rates.append(.01/(np.sqrt(acc)+1e-8))
    rms_rates.append(.01/(np.sqrt(ema)+1e-8))
plt.plot(ada_rates,label="AdaGrad");plt.plot(rms_rates,label="RMSProp")
plt.axvline(30,color="gray",ls="--");plt.ylabel("Coordinate scaling factor")
plt.xlabel("Update (gradient magnitude falls at 30)");plt.legend();plt.show()
'''),
md(r'''## 5. Adam: combine first and second moments

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

Both start at zero. If the expected gradient is constant, $E[m_t]=(1-\beta_1^t)E[g]$. Thus the zero initialization biases the early estimate toward zero. Correct it with

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

$t$ starts at **1** for the first update. This correction addresses initialization bias under the moment assumptions; it does not make a nonstationary gradient history perfectly unbiased.

At the first step, $\hat m_1=g_1$ and $\hat v_1=g_1^2$. Ignoring epsilon, each nonzero coordinate's first update has magnitude approximately $\eta$. That is why gradient scale and learning rate do not interact like ordinary SGD.'''),
code('''def adam_step(theta,gradient,m,v,t,lr=.01,beta1=.9,beta2=.999,eps=1e-8):
    m=beta1*m+(1-beta1)*gradient
    v=beta2*v+(1-beta2)*gradient**2
    mhat=m/(1-beta1**t)
    vhat=v/(1-beta2**t)
    updated=theta-lr*mhat/(np.sqrt(vhat)+eps)
    return updated,m,v,mhat,vhat

theta=np.array([1.,-2.]);m=np.zeros(2);v=np.zeros(2)
rows=[]
for t,g in enumerate([np.array([.2,-.4]),np.array([.1,.3]),np.array([-.2,.1])],start=1):
    theta,m,v,mhat,vhat=adam_step(theta,g,m,v,t)
    rows.append([t,*theta,*m,*v,*mhat,*vhat])
    print(f"step {t}: m={m.round(6)}, v={v.round(6)}, m_hat={mhat.round(6)}, weights={theta.round(6)}")
np.testing.assert_allclose(rows[0][7:9],[.2,-.4])
'''),
md(r'''### When does epsilon change an update?

Unroll the first recurrence to get $m_t=(1-\beta_1)\sum_{j=1}^t\beta_1^{t-j}g_j$. Its weights sum to $1-\beta_1^t$. Replacing $g_j$ with $g_j^2$ gives the same argument for $v_t$, an estimate of the **raw second moment**. Both corrections assume a stationary expected moment over the averaging window.

For the first gradient $g$, the actual step divided by the learning rate has magnitude $|g|/(|g|+\epsilon)$. Predict the magnitudes when $g=0$, $g=\epsilon$, and $g=100\epsilon$. Moving epsilon under the square root changes its units and produces a different update.'''),
code('''eps = 1e-8
grad = np.array([0., eps, 100*eps])
updated, m, v, mhat, vhat = adam_step(np.zeros(3), grad, np.zeros(3), np.zeros(3), 1, lr=1., eps=eps)
np.testing.assert_allclose(-updated, [0., .5, 100/101])
wrong = mhat / np.sqrt(vhat + eps)
print("gradient, corrected first and second moments, actual step, epsilon under root")
print(np.column_stack((grad, mhat, vhat, -updated, wrong)))
assert abs(wrong[1] - .5) > .49
'''),
md(r'''## 6. AdamW: decouple regularization from the gradient moments

Adding $\tfrac\lambda2\|\theta\|^2$ to the objective changes the gradient to $g+\lambda\theta$. With plain SGD this produces the same shrinkage as a factor $(1-\eta\lambda)$.

With Adam, that penalty also enters **both moment estimates** and is divided by the adaptive denominator. It is no longer the same as uniform shrinkage. AdamW instead uses data-loss gradients for the moments and applies

$$\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

The learning-rate factor is still present: decoupled means separate from gradient adaptation, not independent of the learning-rate schedule. The next implementation exposes `m`, `v`, bias-corrected moments, and the two update components. Read the `step` branches alongside the equations above.'''),
code('from dataclasses import dataclass'),
implementation(optimizers.OptimizerConfig),
implementation(optimizers.NumpyOptimizer),
code('''p=np.array([1.,10.]);g=np.zeros(2)
a=NumpyOptimizer(OptimizerConfig(method="adam",lr=.1,weight_decay=.2))
w=NumpyOptimizer(OptimizerConfig(method="adamw",lr=.1,weight_decay=.2))
print("Adam + L2:",a.step(p,g),"second moment:",a.v)
print("AdamW:    ",w.step(p,g),"second moment:",w.v)
np.testing.assert_allclose(w.last["parameters"],[.98,9.8])
assert np.all(w.v==0) and np.all(a.v>0)
# Check the hand-written steps against the consolidated implementation.
for method,expected in [("sgd",sgd_step(p,g,.1)),
                        ("momentum",momentum_step(p,g,np.zeros(2),.1)[0]),
                        ("adagrad",adagrad_step(p,g,np.zeros(2),.1)[0]),
                        ("rmsprop",rmsprop_step(p,g,np.zeros(2),.1)[0]),
                        ("adam",adam_step(p,g,np.zeros(2),np.zeros(2),1,lr=.1)[0])]:
    np.testing.assert_allclose(NumpyOptimizer(OptimizerConfig(method=method,lr=.1)).step(p,g),expected)
'''),
md(r'''## 7. Visualize optimizer trajectories without claiming a universal winner

Use a rotated quadratic with unequal curvature so the coordinate system is not aligned with the valley. Learning rates below are illustrative choices, not a fair hyperparameter optimization of each method. Weight decay is zero here to keep the target objective identical. SGD can be very strong when its rate is appropriate; adaptive methods do not automatically win every problem.'''),
code('''angle=.55
R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
H=R@np.diag([1.,30.])@R.T
rates={"sgd":.04,"momentum":.025,"adagrad":.8,"rmsprop":.04,"adam":.15,"adamw":.15}
trajectories={};curves={}
for name,lr in rates.items():
    opt=NumpyOptimizer(OptimizerConfig(method=name,lr=lr))
    theta=np.array([3.,-2.]);points=[theta.copy()];losses=[float(.5*theta@H@theta)]
    for _ in range(100):
        theta=opt.step(theta,H@theta)
        points.append(theta.copy());losses.append(float(.5*theta@H@theta))
    trajectories[name]=np.array(points);curves[name]=losses
fig,axes=plt.subplots(1,2,figsize=(12,4))
xx,yy=np.meshgrid(np.linspace(-3.5,3.5,180),np.linspace(-3.5,3.5,180))
zz=.5*(H[0,0]*xx**2+2*H[0,1]*xx*yy+H[1,1]*yy**2)
axes[0].contour(xx,yy,zz,levels=np.geomspace(.1,150,15),colors="gray",alpha=.35)
for name,points in trajectories.items():
    axes[0].plot(points[:,0],points[:,1],label=name,alpha=.85)
    axes[1].semilogy(curves[name],label=name)
axes[0].set(xlabel="weight 1",ylabel="weight 2",title="Trajectories")
axes[1].set(xlabel="Update",ylabel="Quadratic loss",title="Declared learning rates, no decay")
axes[1].legend();plt.tight_layout();plt.savefig(OUT/"optimizer-trajectories.png",dpi=140);plt.show()
'''),
md(r'''## 8. Implement AdamW over real model tensors

The class below inherits PyTorch's generic parameter-group/checkpoint container. **Its update equations are ours.** It never invokes `torch.optim.AdamW.step`. PyTorch supplies tensor operations and backpropagation.

Each parameter has its own update count. `grad=None` means skip it entirely, including decay; a zero gradient tensor still advances its moments and applies decay. This distinction matters for frozen or conditionally used parameters. The teaching version excludes fused kernels, sparse/complex tensors, AMSGrad, and mixed-precision optimizer machinery.'''),
implementation(optimizers.ScratchAdamW),
code('''p=torch.nn.Parameter(torch.tensor([1.,-2.],dtype=torch.float64))
q=torch.nn.Parameter(p.detach().clone())
ours=ScratchAdamW([p],lr=.03,betas=(.8,.95),weight_decay=.2)
reference=torch.optim.AdamW([q],lr=.03,betas=(.8,.95),weight_decay=.2,foreach=False)
errors=[]
for g in np.random.default_rng(19).normal(size=(20,2)):
    p.grad=torch.tensor(g);q.grad=torch.tensor(g)
    ours.step();reference.step()
    errors.append(float((p-q).abs().max().detach()))
np.testing.assert_allclose(p.detach().numpy(),q.detach().numpy(),atol=2e-13,rtol=2e-13)
print("Maximum difference across 20 updates:",max(errors))
'''),
md(r'''## 9. The training-loop details around AdamW

Correct updates can still produce incorrect training if loss normalization is wrong. With unequal microbatch target counts, accumulate **loss sums divided by the total number of valid targets**, rather than averaging microbatch means. Clip the total gradient after accumulation and before the optimizer update. Apply the learning-rate schedule at the same optimizer-step index, not once per microbatch.

Warmup gradually raises the rate; cosine decay lowers it later. Checkpoint resume must preserve the moments and step counts as well as model weights. Resetting moments creates a different training trajectory. The repository tests check exact scratch-optimizer resume and token-weighted accumulation.'''),
code('''from llm_tuning.training import TrainConfig, learning_rate_at
schedule=TrainConfig(max_steps=100,warmup_fraction=.1)
plt.plot([learning_rate_at(schedule,t) for t in range(100)])
plt.xlabel("Optimizer update");plt.ylabel("Learning rate");plt.title("Warmup + cosine decay");plt.show()
loss_sums=np.array([2.,18.]);valid_counts=np.array([2,6])
print("Correct token-weighted loss:",loss_sums.sum()/valid_counts.sum())
print("Incorrect equal-microbatch mean:",np.mean(loss_sums/valid_counts))
'''),
md(r'''### Exercise with a fixed data budget

Process 256 examples with batches of 8 or 32, making one update per batch. With zero data gradients and an explicit zero gradient tensor, predict the remaining weight under AdamW. Each step multiplies the weight by $1-\eta_t\lambda$. The cumulative product depends on both the schedule and the number of updates. A larger batch can also change the noise in $g_t$ and its second moment.'''),
code('''for batch in (8, 32):
    steps = 256 // batch
    cfg = TrainConfig(max_steps=steps, learning_rate=.02, weight_decay=.1)
    rates = [learning_rate_at(cfg, t) for t in range(steps)]
    predicted = np.prod([1 - rate * cfg.weight_decay for rate in rates])
    weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    opt = ScratchAdamW([weight], weight_decay=cfg.weight_decay)
    for rate in rates:
        opt.param_groups[0]["lr"] = rate
        weight.grad = torch.zeros_like(weight)
        opt.step()
    assert abs(weight.item() - predicted) < 1e-13
    print(f"{batch=:2d}, {steps=:2d}, remaining weight = {predicted:.7f}")
'''),
md(r'''## 10. Use the implementation in the actual language-model workflow

The configuration below selects `scratch-adamw`, while the default remains PyTorch AdamW. Both train the same initialization and minibatch stream. Small floating-point differences are expected because equivalent formulas can use different operation orders. This experiment compares implementations, not optimizer quality.'''),
code('''from dataclasses import replace
from llm_tuning.training import Trainer
from llm_tuning.model import ModelConfig
from llm_tuning.data import Corpus
corpus=Corpus.load()
model_config=ModelConfig(width=24,heads=4,layers=1,block_size=32,dropout=0)
train_config=TrainConfig(max_steps=20,batch_size=4,seed=21)
standard=Trainer(corpus,model_config,train_config)
standard_metrics=standard.train_to(20)
scratch=Trainer(corpus,model_config,replace(train_config,optimizer="scratch-adamw"))
scratch_metrics=scratch.train_to(20,checkpoint=OUT/"scratch-adamw.pt")
difference=abs(standard_metrics["validation_nll"]-scratch_metrics["validation_nll"])
assert difference<2e-5
print("PyTorch validation NLL:",standard_metrics["validation_nll"])
print("Scratch validation NLL:",scratch_metrics["validation_nll"])
atomic_json(OUT/"optimizer-checks.json",{"max_float64_update_error":max(errors),
    "tiny_model_validation_difference":difference,"standard":standard_metrics,"scratch":scratch_metrics})
'''),
md(r'''## Exercises and worked answers

1. **Set $\beta_1=0$. What remains?** The first moment becomes the current gradient. Adam still retains a bias-corrected second moment; it does not become our uncorrected RMSProp exactly.
2. **Why can a zero gradient change a weight?** Earlier momentum may remain nonzero, and AdamW decay still applies. `None` skips the parameter instead.
3. **Does Adam make learning rate irrelevant?** No. It rescales directions, but the global rate still controls update magnitude and can destabilize training.
4. **Should bias and normalization weights be decayed?** That is a modeling choice. Parameter groups can exclude them. The tiny-model baseline decays all trainable parameters for simplicity; it does not implement a hidden exclusion rule.
5. **Why not reset $t$ every epoch?** Bias correction must reflect that parameter's accumulated optimizer history.

**Read the source:** `optimizers.py` implements these algorithms; `training.py` chooses the optimizer and supplies gradients. Numerical parity tests compare all six NumPy update rules against independent PyTorch implementations.

**Primary references:** [Adam](https://arxiv.org/abs/1412.6980), [Decoupled Weight Decay](https://arxiv.org/abs/1711.05101), [PyTorch AdamW API](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). These are background sources; the numerical examples and implementation here are original.''')]


def tpe_notebook():
    return [
md(r'''# 6 · TPE from scratch: density estimates, ratios, and conditional choices

**Question:** how does a sampler decide which hyperparameter configuration to try next?

We build the sampler here: split observations → estimate densities → sample candidates → score the density ratio → run an experiment → update history. We also implement a one-level conditional tree, so “tree-structured” has an executable meaning.

The default `optuna` study still uses Optuna. This notebook's teaching sampler is available as **`method="tpe"`**, and is deliberately smaller than Optuna. We will distinguish their behavior and compare them empirically without pretending their suggestions should match exactly.

No previous notebook needs to run. Install `.[learn,optuna]` to include the optional library comparison.'''),
code(SETUP.replace('FOLDER','06-tpe')),
code('''from scipy.special import ndtr, ndtri, logsumexp
from scipy.integrate import trapezoid
from llm_tuning.space import Dimension, SearchSpace
'''),
md(r'''## 1. The outer optimization problem

A configuration $x$ might contain learning rate, weight decay, and LoRA rank. Its score $y=f(x)$ is the validation loss after training with those settings. TPE searches over $x$; AdamW updates the weights **inside** each evaluation of $f$.

A GP models $p(y\mid x)$. TPE instead builds two models of where configurations occur:

$$p(x\mid y)=\begin{cases}l(x),&y<y^*\\g(x),&y\ge y^*.\end{cases}$$

Choose the good group from the lowest-loss fraction $\gamma$. The good and bad labels describe **observed loss ranks**, not guaranteed true quality. With few/noisy observations, either group can mislead.

Our finite-sample split uses `ceil(fraction*n)`, capped to keep both groups nonempty. Equal scores are ordered stably; this tie-breaking is arbitrary and contains no quality evidence.'''),
implementation(tpe.split_trials),
code('''space=SearchSpace({"learning_rate":Dimension("float",1e-5,1e-1,log=True)})
rates=[1e-5,8e-5,4e-4,1e-3,3e-3,1e-2,5e-2,1e-1]
params=[{"learning_rate":v} for v in rates]
# Synthetic scores used only to see the density mechanics.
scores=[5.0,4.2,2.5,1.4,1.1,2.1,4.5,6.0]
good_rows,bad_rows=split_trials(params,scores,fraction=.25)
print("Good group:",good_rows)
print("Bad group:",bad_rows)
plt.semilogx(rates,scores,"o-");plt.xlabel("Learning rate");plt.ylabel("Observed validation-like score");plt.show()
'''),
md(r'''## 2. Why does the ratio $l(x)/g(x)$ appear?

Bayes' rule gives $p(y\mid x)=p(x\mid y)p(y)/p(x)$, while the mixture marginal is

$$p(x)=\gamma l(x)+(1-\gamma)g(x).$$

For the threshold-based expected improvement,

$$EI_{y^*}(x)=\int_{-\infty}^{y^*}(y^*-y)p(y\mid x)\,dy
=\frac{l(x)}{\gamma l(x)+(1-\gamma)g(x)}C,$$

where $C=\int_{-\infty}^{y^*}(y^*-y)p(y)\,dy$ does not depend on $x$. Therefore

$$EI_{y^*}(x)\propto\left[\gamma+(1-\gamma)\frac{g(x)}{l(x)}\right]^{-1}.$$

For a fixed split, maximizing this means maximizing $l/g$. The assumptions matter: this is EI under the piecewise conditional density model and a quantile threshold. It is not a claim that the fitted ratio equals the true probability of success, nor the GP's incumbent-based EI.

Use **log l − log g** for numerical stability, especially when multiplying many marginal densities.'''),
code('''ratios=np.array([.1,.5,1.,2.,10.])
gamma=.25
ei_up_to_constant=1/(gamma+(1-gamma)/ratios)
assert np.all(np.diff(ei_up_to_constant)>0)
display(Markdown("| l/g | EI / C |\\n|---:|---:|\\n"+"\\n".join(f"| {r:.1f} | {e:.3f} |" for r,e in zip(ratios,ei_up_to_constant))))
'''),
md(r'''## 3. A Parzen estimator is a mixture of kernels

For transformed observations $u_i\in[0,1]$, place a Gaussian kernel around each. Our bandwidth is the larger adjacent-observation/boundary gap, clipped below by a floor. A positive uniform prior keeps unobserved regions possible.

A Gaussian has mass outside the allowed interval. We use the **truncated density**

$$K_i(u)=\frac{\phi((u-\mu_i)/\sigma_i)}{\sigma_i[\Phi((1-\mu_i)/\sigma_i)-\Phi(-\mu_i/\sigma_i)]},\quad 0\le u\le1.$$

The denominator is essential for normalization. Sampling a full Gaussian and clipping to the bounds would instead create point masses at the endpoints. We sample the truncated CDF using `ndtri`, the inverse standard-normal CDF. SciPy supplies those numerical primitives; the mixture construction and sampling logic are implemented below.'''),
implementation(tpe.Parzen1D),
code('''density=Parzen1D([.05,.08,.12,.7],prior_weight=1,min_bandwidth=.03)
grid=np.linspace(0,1,2001)
pdf=np.exp(density.log_pdf(grid))
samples=density.sample(np.random.default_rng(22),20000)
integral=float(trapezoid(pdf,grid))
assert abs(integral-1)<1e-5
plt.hist(samples,bins=45,density=True,alpha=.35,label="Actual sampled candidates")
plt.plot(grid,pdf,label="Normalized mixture density",lw=2)
plt.xlabel("Normalized parameter");plt.ylabel("Density");plt.legend();plt.show()
print("Numerical density integral:",integral)
print("Centers:",density.centers,"bandwidths:",density.bandwidths)
'''),
md(r'''## 4. Categorical and integer parameters need probability masses

A LoRA rank choice such as `{2,4,8}` can be modeled by smoothed category counts. It has a probability **mass**, not a Gaussian density over arbitrary category labels. We distribute one prior-weight unit uniformly over the categories, preventing a never-seen category from getting zero probability.

The teaching sampler handles small non-log integer ranges as exact categories. It deliberately rejects log-integer domains and more than 256 integer values. Those deserve an explicit discretized-distribution treatment rather than silently rounding samples from the wrong density.'''),
implementation(tpe.CategoricalParzen),
code('''ranks=CategoricalParzen([2,4,8],[4,4,8],prior_weight=1)
print(dict(zip(ranks.choices,ranks.probabilities)))
assert np.all(ranks.probabilities>0) and np.isclose(ranks.probabilities.sum(),1)
plt.bar([str(v) for v in ranks.choices],ranks.probabilities)
plt.xlabel("LoRA rank");plt.ylabel("Smoothed probability mass");plt.show()
'''),
md(r'''## 5. Log parameters and independent joint densities

A log-uniform learning rate becomes uniform under

$$u=\frac{\log x-\log a}{\log b-\log a}.$$

Fit the Parzen estimator in this coordinate. A raw-space density would multiply by the Jacobian $1/[x\log(b/a)]$. That factor cancels in $l(x)/g(x)$ because both groups use the same transform. The code's `log_prob` is explicitly a density in transformed coordinates, not a normalized density in raw learning-rate units.

For several parameters we use $l(x)=\prod_jl_j(x_j)$ and similarly for $g$. This independence assumption misses correlations; different combinations of individually promising values may perform poorly. We use a one-level conditional factorization later, not a general multivariate density estimator.'''),
implementation(tpe.ProductDensity),
code('''l=ProductDensity(space,good_rows);g=ProductDensity(space,bad_rows)
raw_grid=np.geomspace(1e-5,1e-1,500)
points=[{"learning_rate":float(x)} for x in raw_grid]
log_l=np.array([l.log_prob(p) for p in points]);log_g=np.array([g.log_prob(p) for p in points])
fig,axes=plt.subplots(1,2,figsize=(11,4))
axes[0].semilogx(raw_grid,np.exp(log_l),label="l: good")
axes[0].semilogx(raw_grid,np.exp(log_g),label="g: other")
axes[0].set_ylabel("Density in normalized log coordinate");axes[0].legend()
axes[1].semilogx(raw_grid,log_l-log_g,color="#248c76")
axes[1].set_ylabel("log l − log g")
for ax in axes:ax.set_xlabel("Learning rate (raw units)")
plt.tight_layout();plt.savefig(OUT/"tpe-densities.png",dpi=140);plt.show()
'''),
md(r'''## 6. Close the sequential loop

Begin with prior samples until there are enough observations to form density models. Then draw a finite candidate pool from the good density, score each candidate under **both** models, and choose the largest log ratio. After the objective returns, append that measured score and refit.

The finite pool makes acquisition optimization approximate. The prior enables exploration but does not guarantee a fixed exploration probability after best-of-pool selection. The number of startup trials, good fraction, prior weight, bandwidth floor, and candidate count are themselves design choices.'''),
implementation(tpe.IndependentTPE),
code('''sampler=IndependentTPE(space,candidates=64,fraction=.25)
proposal=sampler.suggest(params,scores,np.random.default_rng(17))
best_index=int(np.argmax(sampler.last_log_ratios))
assert proposal==sampler.last_candidates[best_index]
print("Chosen candidate:",proposal)
print("Its log density ratio:",sampler.last_log_ratios[best_index])
plt.scatter([p["learning_rate"] for p in sampler.last_candidates],sampler.last_log_ratios,s=22)
plt.scatter([proposal["learning_rate"]],[sampler.last_log_ratios[best_index]],marker="*",s=160,color="#b13a45")
plt.xscale("log");plt.xlabel("Sampled learning rate");plt.ylabel("log l − log g");plt.show()
'''),
md(r'''### Replay the decision as evidence arrives

Start from the first four measured points above. After each proposal, evaluate a fixed synthetic learning-rate objective and add the result. Before looking at the next panel, predict which region the sampler will revisit. The curves share a transformed density scale. The vertical line marks the next proposal. A uniformly weighted prior keeps unobserved rates possible, while choosing the best of 64 candidates often favors a narrower region.'''),
code('''observed = list(params[:4])
loss_history = list(scores[:4])
rng = np.random.default_rng(37)
sampler = IndependentTPE(space, candidates=64)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
stages = (4, 7, 12)
for count in range(4, 13):
    proposal = sampler.suggest(observed, loss_history, rng)
    if count in stages:
        ax = axes[stages.index(count)]
        good, other = sampler.fit(observed, loss_history)
        for density, label in ((good, "good"), (other, "remaining")):
            ax.semilogx(raw_grid, [np.exp(density.log_prob(p)) for p in points], label=label)
        ax.axvline(proposal["learning_rate"], color="black", ls=":", label="next")
        ax.set(title=f"{count} observations", xlabel="Learning rate")
    observed.append(proposal)
    loss_history.append(float(np.interp(np.log(proposal["learning_rate"]), np.log(rates), scores)))
axes[0].set_ylabel("Density in normalized log rate")
axes[-1].legend()
fig.tight_layout()
fig.savefig(OUT/"sequential-densities.png", dpi=140)
plt.show()
assert len(loss_history) == 13
'''),
md(r'''### How a noisy rank changes the decision

Two near-tied trials straddle the cutoff. Keep their parameters and candidate random seed fixed and change one observed loss. Trace the changed group assignment before interpreting the next learning-rate proposal. On a real run, pairing initializations and minibatch streams reduces one source of variation. A second training seed checks how stable the original ranking was.'''),
code('''near_tie = [2.4, 2.0, 1.01, 1.00]
for last_loss in (1.00, 1.02):
    measured = near_tie[:-1] + [last_loss]
    group, _ = split_trials(params[:4], measured)
    next_point = sampler.suggest(params[:4], measured, np.random.default_rng(17))
    print("good group", group, "next rate", next_point)
    assert group == [params[3 if last_loss == 1.00 else 2]]
'''),
md(r'''## 7. What does “tree-structured” mean?

Suppose the first choice is optimizer type. SGD has a momentum parameter; AdamW has a second-moment coefficient. A momentum value for an AdamW branch is **inactive**, not zero.

For one categorical selector $b$, factor the density as

$$l(b,x_{active})=l(b)\prod_{j\in active(b)}l_j(x_j\mid b).$$

Fit each child's density only to observations where it exists. Empty groups fall back to the prior. Sampling chooses a branch, then samples only that branch's children. The next implementation supports this one-level tree; arbitrary nested conditional graphs are outside its scope. The study CLI constructs this same tree for the full/LoRA branches in `configs/finetune-conditional-tpe.json`. The full branch proposes a learning rate. Only the LoRA branch also proposes rank. The optimizer branches below are a synthetic exercise.'''),
implementation(tpe.BranchDensity),
implementation(tpe.ConditionalTPE),
code('''branches={"sgd":SearchSpace({"momentum":Dimension("float",0,.99)}),
          "adamw":SearchSpace({"beta2":Dimension("float",.8,.999)})}
tree=ConditionalTPE(branches,selector="optimizer")
history=[];values=[];rng=np.random.default_rng(5)
for _ in range(24):
    p=tree.suggest(history,values,rng)
    # An explicitly synthetic conditional objective, not an optimizer benchmark.
    value=(p["momentum"]-.8)**2+.08 if p["optimizer"]=="sgd" else 5*(p["beta2"]-.94)**2+.03
    assert set(p)==({"optimizer","momentum"} if p["optimizer"]=="sgd" else {"optimizer","beta2"})
    history.append(p);values.append(float(value))
print("First five active-only configurations:",history[:5])
print("Best observed configuration:",history[int(np.argmin(values))])
atomic_json(OUT/"conditional-observations.json",{"params":history,"scores":values})
'''),
md(r'''## 8. Compare against random search and Optuna across search seeds

Use a cheap multimodal synthetic objective so many search repetitions are affordable. This checks optimizer behavior; it says nothing about LLM training quality by itself. All methods receive the same number of objective calls.

Optuna's TPE is not expected to match this implementation: bandwidth rules, prior construction, weights, candidate generation, default multivariate behavior, and version-specific details differ. We explicitly request `multivariate=False` and the same startup count for a closer independent-marginal comparison; other details still differ.'''),
code('''import importlib.util
comparison_space=SearchSpace({"x":Dimension("float",0,1)})
def objective(p):
    x=p["x"]
    return float((x-.27)**2+.07*np.sin(16*x))

histories={"random":[],"scratch TPE":[]}
optuna_available=importlib.util.find_spec("optuna") is not None
if optuna_available:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    histories["Optuna TPE"]=[]
for seed in range(8):
    for method in ["random","scratch TPE"]:
        rng=np.random.default_rng(seed);observed=[];scores_seen=[]
        sampler=IndependentTPE(comparison_space)
        for _ in range(24):
            p=comparison_space.sample(rng) if method=="random" else sampler.suggest(observed,scores_seen,rng)
            observed.append(p);scores_seen.append(objective(p))
        histories[method].append(np.minimum.accumulate(scores_seen).tolist())
    if optuna_available:
        study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(
            seed=seed,n_startup_trials=4,multivariate=False))
        study.optimize(lambda trial:objective({"x":trial.suggest_float("x",0,1)}),n_trials=24)
        histories["Optuna TPE"].append(np.minimum.accumulate([t.value for t in study.trials]).tolist())
for method,curves in histories.items():
    values_array=np.array(curves)
    plt.plot(range(1,25),np.median(values_array,axis=0),label=method)
    plt.fill_between(range(1,25),np.quantile(values_array,.25,axis=0),np.quantile(values_array,.75,axis=0),alpha=.15)
plt.xlabel("Objective calls");plt.ylabel("Best observed loss");plt.title("Median and interquartile range over 8 search seeds")
plt.legend();plt.tight_layout();plt.savefig(OUT/"tpe-search-comparison.png",dpi=140);plt.show()
atomic_json(OUT/"synthetic-comparison.json",histories)
'''),
md(r'''## 9. Use TPE and our AdamW together on a real training objective

Here the outer sampler is implemented in this project and the inner optimizer uses our explicit tensor updates. The decoder, dataset, validation objective, checkpointing, and reporting remain the established workflow. This is small CPU training, not a simulated objective. Four startup trials mean only trials five and six use density-based proposals in this short smoke experiment.'''),
code('''from llm_tuning.study import Study, StudyConfig
cfg=StudyConfig(method="tpe",trials=6,max_steps=20,min_steps=5,seed=17,
    model={"width":24,"heads":4,"layers":1,"block_size":32,"dropout":0},
    training={"batch_size":4,"seed":42,"optimizer":"scratch-adamw"})
result=Study(cfg,OUT/"real-training").run()
assert result["optimizer_updates"]==120
print("Best validation NLL:",result["best"]["validation_nll"])
print("Selected parameters:",result["best"]["params"])
print("Test data was not used to select these parameters.")
'''),
md(r'''## Exercises and worked answers

1. **Why not simply maximize l(x)?** It can favor regions common to good and bad trials. The ratio discounts regions also likely under bad observations.
2. **Can the score tell us an expected numerical loss?** No. It is an acquisition ranking from fitted group densities, not a regression prediction.
3. **What breaks if inactive parameters are filled with zero?** Zeros become fake observations and alter child densities and ratios.
4. **What if every loss is tied?** The split has no quality signal; our stable tie-breaking can still create arbitrary density differences. Treat the proposals as unsupported by quality evidence.
5. **What can independent marginals miss?** Interactions such as “large learning rate works only with this batch size.” The conditional example handles branch membership, not all within-branch correlations.
6. **Which change makes this Optuna-equivalent?** None of these small choices alone. This is a teaching implementation, with intentionally explicit assumptions; Optuna is a separate library implementation.

Try changing candidate count, prior weight, bandwidth floor, or good fraction. Inspect actual density curves before interpreting a changed best score. Do not tune these choices on your final test split.

**Primary references:** [Bergstra et al., Algorithms for Hyper-Parameter Optimization](https://papers.nips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf), [Optuna TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).''')]


def allocation_notebook():
    return [
md(r'''# 7 · Resource allocation: successive halving, Hyperband, and PBT

**Question:** which training runs should receive more compute, and what happens when an early ranking is wrong?

We derive the allocation rules, trace an early-pruning failure case, count incremental training updates, and inspect actual population inheritance. The cheap learning curves are explicitly synthetic; a separate final experiment trains real tiny transformers.

This notebook is independent of the others and uses the same tested scheduling code as the CLI. Complete implementations of the short scheduling functions appear below.'''),
code(SETUP.replace('FOLDER','07-allocation')),
md(r'''## 1. Successive halving

Start $n$ configurations at budget $r$. Rank them on validation loss, retain $\lceil n/\eta\rceil$, and raise the cumulative budget by a factor $\eta$. Repeat until the maximum budget $R$.

The objective receives a **cumulative** target. A survivor promoted from 3 to 9 updates needs six additional updates. Restarting it from scratch would change the experiment and waste previous work. Preserve model weights, optimizer moments, sampler state, and RNG. Use the same final learning-rate schedule horizon at every rung.'''),
implementation(search.budgets),
implementation(search.halving),
md(r'''## 2. A failure case: the early leader is not the final winner

Early stopping assumes early validation performance provides useful evidence about later performance. It is a heuristic. The following curves deliberately include a slow starter that would eventually beat a fast starter. We can inspect the full curves here only because the objective is synthetic; real pruning cannot know the counterfactual final loss for free.'''),
code('''def learning_curve(kind,steps):
    if kind=="fast":return .5+2*np.exp(-steps/1.5)
    if kind=="slow":return .05+3*np.exp(-steps/12)
    return .8+2*np.exp(-steps/3)

steps=np.arange(1,28)
for kind in ["fast","slow","middle"]:
    plt.plot(steps,learning_curve(kind,steps),label=kind)
plt.axvline(3,color="gray",ls="--",label="First elimination")
plt.xlabel("Cumulative optimizer updates");plt.ylabel("Synthetic validation loss")
plt.legend();plt.show()
'''),
code('''spent={};calls=[]
def objective(trial,params,budget):
    extra=budget-spent.get(trial,0)
    assert extra>=0
    spent[trial]=budget
    loss=float(learning_curve(params["kind"],budget))
    calls.append({"trial":trial,"kind":params["kind"],"budget":budget,"added":extra,"loss":loss})
    return loss

configs=[{"kind":kind} for kind in ["fast","slow","middle"]]
observations=halving(objective,configs,budgets(3,27,3),eta=3)
for row in calls:print(row)
selected=min([r for r in observations if r["budget"]==27],key=lambda r:r["score"])
oracle=min(configs,key=lambda p:learning_curve(p["kind"],27))
print("SH selected:",selected["params"],"| full-budget oracle:",oracle)
print("Actual cumulative work:",sum(r["added"] for r in calls),"| train every config fully:",3*27)
assert selected["params"]["kind"]=="fast" and oracle["kind"]=="slow"
assert sum(r["added"] for r in calls)==33
'''),
md(r'''## 3. Why Hyperband uses several brackets

A small initial budget explores many candidates but risks discarding late bloomers. A large initial budget explores fewer candidates with more reliable evidence. Hyperband combines these choices.

For maximum resource $R$, minimum resource $r_{min}$, and reduction factor $\eta$,

$$s_{max}=\lfloor\log_\eta(R/r_{min})\rfloor,\quad
n_s=\left\lceil\frac{s_{max}+1}{s+1}\eta^s\right\rceil,\quad
r_s\approx R\eta^{-s}.$$

For each $s$ from $s_{max}$ down to zero, start $n_s$ configurations and run $s+1$ rungs. Our implementation rounds integer budgets and forces the final rung to exactly $R$. It uses ceil survivor counts, so nominal paper budgets and actual integer compute can differ.'''),
implementation(search.hyperband_brackets),
code('''brackets=hyperband_brackets(1,9,3)
print("s, initial configurations, cumulative budgets")
for s,n,rungs in brackets:print(s,n,rungs)
assert brackets==[(2,9,[1,3,9]),(1,5,[3,9]),(0,3,[9])]
rows=[]
for s,n,rungs in brackets:
    active=n;previous=0;physical=0;naive=0
    for rung in rungs:
        physical+=active*(rung-previous)
        naive+=active*rung
        previous=rung
        active=max(1,math.ceil(active/3))
    rows.append((s,n,physical,naive))
display(Markdown("| Bracket | Initial trials | Updates with continuation | Sum of rung budgets |\\n|---:|---:|---:|---:|\\n"+
                 "\\n".join(f"| {s} | {n} | {physical} | {naive} |" for s,n,physical,naive in rows)))
'''),
md(r'''## 4. Verify the actual Hyperband scheduler

Now run the existing generic search function over the same synthetic objective. Every event logs cumulative and incremental resources. A winner must have reached the common final budget; low-budget and full-budget scores are not interchangeable.'''),
code('''from llm_tuning.search import run_search
from llm_tuning.space import SearchSpace, Dimension
space=SearchSpace({"kind":Dimension("categorical",choices=("fast","slow","middle"))})
spent.clear();calls.clear()
hb=run_search("hyperband",space,objective,min_steps=3,max_steps=27,eta=3,seed=17)
finalists=[r for r in hb if r["budget"]==27]
print("Configurations:",len(spent),"| full-budget observations:",len(finalists))
print("Incremental optimizer updates:",sum(r["added"] for r in calls))
print("Best finalist:",min(finalists,key=lambda r:r["score"]))
atomic_json(OUT/"hyperband-trace.json",calls)
'''),
md(r'''## 5. PBT changes both weights and hyperparameters

Population-Based Training trains a set of workers. At each comparison point, weaker workers **exploit** stronger workers by inheriting their state, then **explore** by perturbing hyperparameters. In this project, the bottom quarter copies a donor from the top half; learning rate and weight decay are multiplied by 0.8 or 1.2 and clipped to their bounds.

A checkpoint contains more than weights. Copying AdamW weights but leaving the recipient's unrelated moment estimates creates a mismatched state. The scalar example below uses momentum to make that issue visible. This is a state-transfer illustration, not a complete PBT benchmark.'''),
code('''from llm_tuning.optimizers import NumpyOptimizer, OptimizerConfig
from copy import deepcopy
parent=NumpyOptimizer(OptimizerConfig(method="momentum",lr=.05,momentum=.9))
child=NumpyOptimizer(OptimizerConfig(method="momentum",lr=.05,momentum=.9))
p=np.array([3.]);c=np.array([-3.])
for _ in range(4):
    p=parent.step(p,p-1)
    c=child.step(c,c-1)
correct=deepcopy(parent)
wrong=deepcopy(child)
next_correct=correct.step(p,p-1)
next_wrong=wrong.step(p,p-1)
print("Same inherited weight:",p)
print("With parent momentum:",next_correct,"| with unrelated child momentum:",next_wrong)
assert not np.allclose(next_correct,next_wrong)
'''),
md(r'''## 6. Read the real exploit/explore implementation

The project is synchronous and serial. It is not the distributed asynchronous algorithm from the original PBT paper. Donors and recipients are disjoint within an exchange, avoiding accidental copy cascades. Each recipient keeps its own RNG stream and physical compute counters. The code copies both model and optimizer state, changes hyperparameters, and records lineage.

Checkpoints for all workers are written before committing the round manifest. Resume uses the last committed round; unfinished round work can be repeated. That protects state consistency, but repeated discarded work is not included in the committed timing counters.'''),
code('''import inspect
from llm_tuning.study import Study, StudyConfig
source=inspect.getsource(Study._pbt)
# Show the actual state-transfer block, with surrounding statements.
start=source.index("                for loser in order[-count:]:")
end=source.index("            checkpoints = []",start)
print(source[start:end])
'''),
md(r'''## 7. Run a small real PBT population and inspect its schedule

Four workers train tiny transformers for 12 updates, exchanging state every four updates. This is intentionally a small mechanics demonstration. A final learning rate is not the full learned solution: the inherited weights and preceding schedule matter. That is why PBT finalization evaluates its actual selected checkpoint rather than retraining only its last hyperparameters.'''),
code('''cfg=StudyConfig(method="pbt",trials=4,max_steps=12,min_steps=4,seed=17,
    model={"width":24,"heads":4,"layers":1,"block_size":32,"dropout":0},
    training={"batch_size":4,"seed":42})
summary=Study(cfg,OUT/"real-pbt").run()
lineage=json.loads((OUT/"real-pbt"/"lineage.json").read_text())
events=json.loads((OUT/"real-pbt"/"events.json").read_text())
for event in lineage:print(event)
assert summary["optimizer_updates"]==48
assert all(e["donor"]!=e["recipient"] for e in lineage)
print("Best full-budget NLL:",summary["best"]["validation_nll"])
for worker in sorted({e["trial_id"] for e in events}):
    rows=[e for e in events if e["trial_id"]==worker]
    plt.step([r["budget"] for r in rows],[r["params"]["learning_rate"] for r in rows],where="pre",marker="o",label=worker)
plt.yscale("log");plt.xlabel("Cumulative update at evaluation")
plt.ylabel("Base learning rate used for the preceding interval")
plt.legend(fontsize=8);plt.tight_layout();plt.savefig(OUT/"pbt-learning-rates.png",dpi=140);plt.show()
'''),
md(r'''## Exercises and worked answers

1. **Why not rank every observation together?** A 3-update score and a 27-update score represent different resource levels. Use same-rung comparisons and full-budget finalists.
2. **Does Hyperband guarantee saving a slow starter?** No. Brackets diversify the budget strategy, but finite random sampling and pruning can still miss it.
3. **Does PBT preserve independent trials?** No. Descendants share ancestry. Treat the final population as correlated trajectories.
4. **Is the final LR sufficient to reproduce PBT?** No. Preserve the schedule, optimizer/model state, and lineage—or rerun the whole algorithm with controlled randomness.
5. **When would equal optimizer updates be unfair?** Different batch sizes, context lengths, architectures, and hardware change compute per update. Compare token counts and measured cost as well.

**Next:** combine notebook 06's proposal mechanism with a resource scheduler only after defining how censored/partial observations enter the density models. This release does not silently treat pruned trials as full-budget failures or claim to implement BOHB/ASHA.

**Primary references:** [Hyperband](https://arxiv.org/abs/1603.06560), [Population Based Training](https://arxiv.org/abs/1711.09846).''')]


if __name__ == '__main__':
    write('05_optimizers_from_scratch.ipynb',optimizers_notebook())
    write('06_tpe_from_scratch.ipynb',tpe_notebook())
    write('07_resource_allocation.ipynb',allocation_notebook())
    print('Wrote three algorithm notebooks')
