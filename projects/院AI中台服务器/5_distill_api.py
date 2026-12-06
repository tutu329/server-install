"""本地同步 on-policy 蒸馏。API 进程仅加载 schema；模型仅在持有 GPU 租约的 worker 内加载。"""

import inspect
import json
import math
import random
import time
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DistillError(ValueError):
    def __init__(self, field, message, code="INVALID_DISTILL_CONFIG"):
        super().__init__(message)
        self.field, self.code = field, code


def require(condition, field, message):
    if not condition:
        raise DistillError(field, message)


class Message(Schema):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class Sample(Schema):
    student_messages: list[Message] = Field(min_length=1)
    teacher_context: str = ""
    source_id: str = ""
    enable_thinking: bool = False
    metadata: dict = Field(default_factory=dict)


def normalize(row):
    try:
        s = Sample.model_validate(row)
    except ValidationError as exc:
        raise DistillError("sample", str(exc), "INVALID_SAMPLE") from exc
    roles = [m.role for m in s.student_messages]
    if roles[0] == "system":
        roles = roles[1:]
    require(roles and roles[-1] == "user" and
            all(role == ("assistant" if i % 2 else "user") for i, role in enumerate(roles)),
            "student_messages", "需要可选 system 和交替 user/assistant，以 user 结束")
    return s.model_dump()


class Teacher(Schema):
    source: Literal["student_at_job_start", "registered_model"] = "student_at_job_start"
    model_id: str | None = None
    update: Literal["frozen", "ema", "live"] = "frozen"
    ema_alpha: float | None = Field(None, gt=0, le=1, description="每步 EMA 中新学生的权重")
    context_mode: Literal["same", "system", "demonstration"] = "same"
    context_text: str | None = Field(None, min_length=1, description="任务级材料；省略则按行取 teacher_context")


class Objective(Schema):
    direction: Literal["forward", "reverse"] = "forward"
    estimator: Literal["full_vocab", "top_k", "sampled_token"] = "full_vocab"
    support: Literal["student", "teacher"] | None = None
    k: int | None = Field(None, ge=1)
    tail: Literal["truncate", "bucket", "renormalize"] | None = None
    update_rule: Literal["direct", "policy_gradient"] = "direct"
    temperature: float = Field(1.0, gt=0, le=10, description="师生 logits 同除该温度；无 T² 乘数")


class Rollout(Schema):
    source: Literal["current_student"] = "current_student"
    temperature: float = Field(1.0, gt=0, le=10)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(0, ge=0)
    max_new_tokens: int = Field(128, ge=1, le=32768)


class Adapter(Schema):
    rank: int = Field(16, ge=1, le=512)
    alpha: int = Field(32, ge=1, le=4096)
    target_modules: str | list[str] = "all-linear"


class DistillRequest(Schema):
    task_type: Literal["distill"]
    preset_id: Literal["facts_forward", "facts_reverse", "thinking_machines_opd", "opcd_system",
                       "opcd_experience", "sdft_ema", "teacher_topk_tail"] = "facts_forward"
    preset_version: Literal[1] = 1
    dataset_version_id: str
    model_id: str = "base"
    teacher: Teacher = Field(default_factory=Teacher)
    objective: Objective = Field(default_factory=Objective)
    rollout: Rollout = Field(default_factory=Rollout)
    name: str = Field("distillation", max_length=200)
    finetune: Literal["lora"] = "lora"
    lora: Adapter = Field(default_factory=Adapter)
    gpu_ids: list[int | str] = Field(default_factory=lambda: [0, 1], min_length=1, max_length=2,
                                      description="首卡为学生；可选第二张卡为教师。单卡时两角色同卡")
    epochs: int = Field(1, ge=1)
    max_steps: int | None = Field(None, ge=1)
    train_batch_size: int = Field(1, ge=1, le=1024, description="同一策略采样，每条样本反向并累积，随后统一更新")
    learning_rate: float = Field(0.0001, gt=0, le=1)
    save_freq: int = Field(-1, ge=-1, description="-1 表示仅末步")
    seed: int = Field(42, ge=0, le=2**31-1)


class DryRun(Schema):
    config: DistillRequest
    sample_index: int = Field(0, ge=0, description="准备后的 train 分区，从零开始")
    fixed_response: str | None = Field(None, min_length=1, description="只编码这段回答，不自动追加 EOS")


FACTS = "https://arxiv.org/html/2607.11020v3"
OPCD = "https://github.com/microsoft/LMOps/tree/main/opcd"
SDFT = "https://github.com/idanshen/Self-Distillation"
TINKER = "https://thinkingmachines.ai/blog/on-policy-distillation/"
VERL = "https://verl.readthedocs.io/en/latest/algo/opd.html"


def recipe(title, source, notes, teacher, objective):
    return dict(title=title, source=source, notes=notes, version=1,
                teacher=Teacher(**teacher).model_dump(), objective=Objective(**objective).model_dump())


student_topk = dict(direction="reverse", estimator="top_k", support="student", k=256, tail="truncate")
PRESETS = {
    "facts_forward": recipe("事实写入 · 正向全词表", FACTS, "主实验的一次写入。下一轮显式选择上轮导出模型。",
                            {"context_mode": "system"}, {}),
    "facts_reverse": recipe("事实写入 · 逆向全词表", FACTS, "与正向组共享教师和数据设置。",
                            {"context_mode": "system"}, {"direction": "reverse"}),
    "thinking_machines_opd": recipe("Thinking Machines · 在线策略梯度", TINKER,
        "填写 teacher.model_id。同步单次更新，逐 token 优势为 log T − log S_rollout。",
        {"source": "registered_model"}, {"direction": "reverse", "estimator": "sampled_token",
                                         "update_rule": "policy_gradient"}),
    "opcd_system": recipe("微软 OPCD · 系统提示词", OPCD,
        "冻结教师看到系统指令。材料可按任务设置或来自每条样本。", {"context_mode": "system"}, student_topk),
    "opcd_experience": recipe("微软 OPCD · 经验巩固", OPCD,
        "输入已经提炼的经验；对应 consolidation 阶段。", {"context_mode": "system"}, student_topk),
    "sdft_ema": recipe("SDFT · 专家演示和 EMA", SDFT, "采用作者澄清的实验方向；在 LoRA 参数上做 EMA。",
        {"context_mode": "demonstration", "update": "ema", "ema_alpha": 0.01}, {}),
    "teacher_topk_tail": recipe("通用 · 教师 top-k 加尾部桶", VERL,
        "k 个教师 token 加其他词总量，在 k+1 类上计算 KL。填写 teacher.model_id。",
        {"source": "registered_model"}, {"estimator": "top_k", "support": "teacher", "k": 128, "tail": "bucket"}),
}


def catalog():
    result = {}
    for key, preset in PRESETS.items():
        example = dict(task_type="distill", preset_id=key, preset_version=preset["version"],
                       dataset_version_id="<dataset_version_id>", model_id="base")
        if preset["teacher"]["source"] == "registered_model":
            example["teacher"] = {"model_id": "<registered_teacher_id>"}
        result[key] = {
            **preset, "request_example": example, "rollout": Rollout().model_dump(),
            "needs_context": preset["teacher"]["context_mode"] != "same",
            "scope": "训练机制预设。模型、步数、采样长度和学习率按本次请求生效。",
        }
    return result


def resolve(r):
    require(r.preset_id in PRESETS, "preset_id", "未知蒸馏预设")
    preset = PRESETS[r.preset_id]
    cfg = r.model_dump()
    overrides = {}
    for key in ("teacher", "objective"):
        edits = getattr(r, key).model_dump(exclude_unset=True)
        overrides[key] = {k: v for k, v in edits.items() if v != preset[key][k]}
        cfg[key] = {**preset[key], **edits}
    t, o = Teacher(**cfg["teacher"]), Objective(**cfg["objective"])
    require(bool(t.model_id) == (t.source == "registered_model"), "teacher.model_id",
            "registered_model 需要 model_id；学生快照使用请求顶层的 model_id")
    require(t.update == "frozen" or t.source == "student_at_job_start", "teacher.update",
            "EMA 和 live 需要学生起点")
    require((t.update == "ema") == (t.ema_alpha is not None), "teacher.ema_alpha", "仅 EMA 需要 ema_alpha")
    require(t.context_text is None or t.context_text.strip(), "teacher.context_text", "教师材料不能全为空白")
    require(t.context_mode != "same" or t.context_text is None, "teacher.context_text", "same 模式不接收材料")
    require(t.update != "live" or len(r.gpu_ids) == 1, "gpu_ids", "live 共享学生权重，使用一张卡")
    sparse = o.estimator == "top_k"
    require(all((v is not None) == sparse for v in (o.support, o.k, o.tail)), "objective",
            "top_k 需要 support、k、tail；切回其他估计方式请将三者清空")
    sampled = o.estimator == "sampled_token"
    require((o.update_rule == "policy_gradient") == sampled and (not sampled or o.direction == "reverse"),
            "objective.update_rule", "sampled_token 仅支持 reverse + policy_gradient；分布损失使用 direct")
    require(not sampled or (r.rollout.temperature == o.temperature == r.rollout.top_p == 1
                            and r.rollout.top_k == 0), "rollout",
            "该策略梯度实现使用温度 1 和完整采样分布，保证采样概率与用于更新的策略一致")
    require(r.save_freq != 0, "save_freq", "save_freq 应为 -1 或正整数")
    cfg["overrides_from_recipe"] = overrides
    cfg["backend"] = "local_transformers"
    cfg["teacher_scores"] = ("sampled_token" if sampled else "full_vocab" if not sparse else
                             "student_selected_ids" if o.support == "student" else "teacher_topk")
    return cfg


def runtime_probe():
    """Runs in an isolated process, never initializes CUDA in the HTTP process."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        import pyarrow.parquet
        devices = []
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                props = torch.cuda.get_device_properties(index)
                devices.append(dict(uuid=str(getattr(props, "uuid", "")).removeprefix("GPU-").lower(),
                                    name=props.name, bf16=torch.cuda.is_bf16_supported(including_emulation=False)))
        return {"devices": devices, "error": None}
    except Exception as exc:
        return {"devices": [], "error": str(exc)}


def capabilities(gpus, runtime):
    versions = {}
    for name in ("torch", "transformers", "peft", "pyarrow", "accelerate"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    missing = [name for name, v in versions.items() if v is None]
    reasons = (["缺少 " + ", ".join(missing)] if missing else [])
    if not gpus.get("available") or not gpus.get("gpus"):
        reasons.append("未检测到 NVIDIA GPU")
    if runtime["error"]:
        reasons.append(runtime["error"])
    elif not any(device["bf16"] for device in runtime["devices"]):
        reasons.append("当前 PyTorch 未检测到可用的 BF16 CUDA 设备")
    return dict(backend="local_transformers", available=not reasons, reasons=reasons, versions=versions,
                devices=runtime["devices"],
                checks="依赖导入、CUDA 和 BF16 探测；选定模型的实际前向、反向与容量由 dry-run 检查",
                estimators=["full_vocab", "top_k", "sampled_token"], finetune=["lora"],
                presets={key: {"available": not reasons, "version": value["version"]} for key, value in PRESETS.items()})


def tokenizer_compatible(student, teacher):
    # Compare ID semantics, including special-token roles. Templates and context
    # limits can differ: each model renders its own prefix for the same response IDs.
    return (student.get_vocab() == teacher.get_vocab()
            and student.special_tokens_map == teacher.special_tokens_map)


def prompt_ids(tok, messages, thinking):
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=thinking, return_dict=False)
    if not ids:
        raise DistillError("student_messages", "模板生成了空 prompt")
    return list(ids)


def encode_sample(tok, row):
    return dict(input_ids=prompt_ids(tok, row["student_messages"], row["enable_thinking"]),
                student_messages=row["student_messages"], teacher_context=row["teacher_context"],
                enable_thinking=row["enable_thinking"])


def teacher_prompt(tok, row, teacher):
    messages = [dict(m) for m in row["student_messages"]]
    mode = teacher["context_mode"]
    if mode != "same":
        material = teacher["context_text"] or row["teacher_context"]
        require(bool(material.strip()), "teacher.context_text", "该预设需要任务级或样本级 teacher_context")
        if mode == "system":
            if messages[0]["role"] == "system":
                messages[0]["content"] += "\n\n" + material
            else:
                messages.insert(0, {"role": "system", "content": material})
        else:
            messages[-1]["content"] += ("\n\nAn example response to this question:\n" + material
                                       + "\n\nNow answer the question in your own words.")
    result = prompt_ids(tok, messages, row["enable_thinking"])
    if mode != "same":
        require(result != prompt_ids(tok, row["student_messages"], row["enable_thinking"]),
                "teacher.context_mode", "模板没有把教师材料编码进输入，请检查模板或材料")
    return result


def objective_terms(student, teacher, targets, objective, behavior=None):
    """One row per response position. Teacher and support selection never receive gradients."""
    import torch
    o = objective
    s = (student.float() / o["temperature"]).log_softmax(-1)
    t = (teacher.detach().float() / o["temperature"]).log_softmax(-1)
    if o["estimator"] == "sampled_token":
        s = s.gather(-1, targets[:, None]).squeeze(-1)
        t = t.gather(-1, targets.to(t.device)[:, None]).squeeze(-1).to(s.device)
        old = s.detach() if behavior is None else behavior.detach().to(s.device)
        advantage = (t - old).detach()
        return -(s - old).exp() * advantage, old - t, None
    support_mass = None
    if o["estimator"] == "top_k":
        k = o["k"]
        require(k <= s.size(-1), "objective.k", "k 超出模型词表大小")
        ids = (s.detach() if o["support"] == "student" else t).topk(k, dim=-1).indices
        s = s.gather(-1, ids.to(s.device))
        t = t.gather(-1, ids.to(t.device))
        with torch.no_grad():
            support_mass = torch.stack((s.exp().sum(-1), t.exp().sum(-1).to(s.device)), dim=-1)
        if o["tail"] == "renormalize":
            s, t = s.log_softmax(-1), t.log_softmax(-1)
        elif o["tail"] == "bucket" and k < student.size(-1):
            # logsumexp over excluded logits avoids catastrophic cancellation at mass ~1.
            def add_tail(selected, logits):
                scaled = logits.float() / o["temperature"]
                tail = scaled.scatter(-1, ids.to(scaled.device), -torch.inf).logsumexp(-1)
                return torch.cat([selected, (tail - scaled.logsumexp(-1))[:, None]], -1)
            s, t = add_tail(s, student), add_tail(t, teacher.detach())
    t = t.to(s.device)
    p, q = (t, s) if o["direction"] == "forward" else (s, t)
    values = (p.exp() * (p - q)).sum(-1)
    return values, values.detach(), support_mass


def load_model(spec, device, dtype, adapter=None, trainable=False, restore=None):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        spec["base_path"], local_files_only=True, trust_remote_code=False,
        torch_dtype=dtype, device_map={"": device})
    path = restore or spec["adapter_path"]
    if path:
        model = PeftModel.from_pretrained(model, str(path), is_trainable=trainable, local_files_only=True)
    elif adapter:
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=adapter["rank"],
            lora_alpha=adapter["alpha"], target_modules=adapter["target_modules"], lora_dropout=0.0))
    if not trainable:
        model.requires_grad_(False)
    # Deterministic scoring and no dropout mismatch with generation. eval() retains autograd.
    return model.eval()


class LocalTrainer:
    def __init__(self, cfg, tokenizer, devices, resume=None):
        import torch
        self.cfg, self.tok = cfg, tokenizer
        self.student_device, self.teacher_device = devices[0], devices[-1]
        self.teacher_tok = tokenizer
        if cfg["teacher_model"]["tokenizer_path"] != cfg["student_model"]["tokenizer_path"]:
            from transformers import AutoTokenizer
            self.teacher_tok = AutoTokenizer.from_pretrained(cfg["teacher_model"]["tokenizer_path"],
                                                              local_files_only=True, trust_remote_code=False)
        dtype = torch.bfloat16 if self.student_device.type == "cuda" else torch.float32
        torch.manual_seed(cfg["seed"])
        self.student = load_model(cfg["student_model"], self.student_device, dtype, cfg["lora"], True,
                                  resume / "adapter" if resume else None)
        t = cfg["teacher"]
        self.ema_pairs = []
        if t["update"] == "live":
            self.teacher = self.student
        elif t["update"] == "ema":
            self.teacher = load_model(cfg["student_model"], self.teacher_device, dtype, cfg["lora"],
                                      restore=resume / "ema" if resume else None)
            teacher_params = dict(self.teacher.named_parameters())
            with torch.no_grad():
                for name, param in self.student.named_parameters():
                    if param.requires_grad:
                        shadow = teacher_params[name]
                        if not resume:
                            shadow.copy_(param)
                        self.ema_pairs.append((param, shadow))
        else:
            self.teacher = load_model(cfg["teacher_model"], self.teacher_device, dtype)
        self.params = [p for p in self.student.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(self.params, lr=cfg["learning_rate"], weight_decay=0.0, foreach=False)
        self.step = 0
        if resume:
            state = torch.load(resume / "training.pt", map_location="cpu", weights_only=True)
            self.optim.load_state_dict(state["optimizer"])
            self.step = state["step"]
            torch.set_rng_state(state["cpu_rng"])
            if self.student_device.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.positions_limit = cfg["max_prompt_length"]
        self.context_limits = [getattr(m.config, "max_position_embeddings", None)
                               for m in (self.student, self.teacher)]

    def response_logits(self, model, prompt, answer, device):
        import torch
        seq = torch.tensor([prompt + answer[:-1]], device=device)
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        opts = {"logits_to_keep": len(answer)} if "logits_to_keep" in inspect.signature(base.forward).parameters else {}
        logits = model(input_ids=seq, use_cache=False, **opts).logits
        return logits[0, -len(answer):]

    def sample(self, prompt):
        import torch
        from transformers import GenerationConfig
        opts = self.cfg["rollout"]
        ids = torch.tensor([prompt], device=self.student_device)
        sampled = self.cfg["objective"]["estimator"] == "sampled_token"
        eos = self.student.generation_config.eos_token_id
        if eos is None:
            eos = self.tok.eos_token_id
        pad = self.tok.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        generation = GenerationConfig(do_sample=True, temperature=opts["temperature"], top_p=opts["top_p"],
            top_k=opts["top_k"], max_new_tokens=opts["max_new_tokens"], eos_token_id=eos, pad_token_id=pad,
            return_dict_in_generate=True, output_scores=sampled)
        # Some model generation configs inject repetition penalties, forced tokens or
        # truncation. An isolated worker uses the actual declared sampling policy.
        self.student.generation_config = generation
        with torch.no_grad():
            result = self.student.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                           generation_config=generation)
        answer = result.sequences[0, len(prompt):].tolist()
        old = None
        if sampled:
            old = torch.stack([score[0].float().log_softmax(-1)[token]
                               for score, token in zip(result.scores, answer, strict=True)])
        return answer, old

    def example(self, row, fixed=None, diagnostic=False):
        import torch
        from torch.utils.checkpoint import checkpoint
        student_ids = row["input_ids"]
        teacher_ids = teacher_prompt(self.teacher_tok, row, self.cfg["teacher"])
        cap = self.cfg["rollout"]["max_new_tokens"]
        for prefix, limit in zip((student_ids, teacher_ids), self.context_limits):
            require(len(prefix) <= self.positions_limit, "max_length", "师生提示超出准备版本的长度上限")
            require(not limit or len(prefix) + cap <= limit, "rollout.max_new_tokens", "提示和回答预算超出模型上下文")
        if fixed is None:
            answer, behavior = self.sample(student_ids)
        else:
            answer = self.tok.encode(fixed, add_special_tokens=False)
            require(0 < len(answer) <= cap, "fixed_response", "固定回答为空或超过 max_new_tokens")
            behavior = None
        require(bool(answer), "rollout", "回答没有有效 token")
        with torch.no_grad():
            teacher = self.response_logits(self.teacher, teacher_ids, answer, self.teacher_device)
        student = self.response_logits(self.student, student_ids, answer, self.student_device)
        require(student.shape == teacher.shape, "teacher.model_id", "师生 logits 形状不一致")
        targets = torch.tensor(answer, device=student.device)
        o = self.cfg["objective"]

        def terms(s, t, ids, old):
            return objective_terms(s, t, ids, o, old)

        losses, values, support_masses = [], [], []
        for start in range(0, len(answer), 32):
            sl = slice(start, start + 32)
            args = (student[sl], teacher[sl], targets[sl], None if behavior is None else behavior[sl])
            if torch.is_grad_enabled():
                loss, value, mass = checkpoint(terms, *args, use_reentrant=False)
            else:
                loss, value, mass = terms(*args)
            losses.append(loss)
            values.append(value)
            if mass is not None:
                support_masses.append(mass)
        loss = torch.cat(losses)
        value = torch.cat(values)
        info = dict(tokens=len(answer), objective_value=value.mean().item(), at_length_limit=len(answer) == cap)
        if support_masses:
            info["student_topk_mass"], info["teacher_topk_mass"] = torch.cat(support_masses).mean(0).tolist()
        if diagnostic:
            count = min(len(answer), 32)
            role = o["support"]
            info.update(student_prompt=self.tok.decode(student_ids), teacher_prompt=self.teacher_tok.decode(teacher_ids),
                        student_response_start=len(student_ids), teacher_response_start=len(teacher_ids),
                        response_ids=answer, response=self.tok.decode(answer), per_token_value=value.tolist(),
                        per_token_loss=loss.detach().tolist(), fixed_response=fixed is not None)
            if role:
                scores = student if role == "student" else teacher
                probs = (scores[:count].detach().float() / o["temperature"]).log_softmax(-1)
                values, ids = probs.topk(o["k"], dim=-1)
                info["support_preview"] = dict(source=role, k=o["k"], first_ids=ids[:, :16].tolist(),
                                               probability_mass=values.exp().sum(-1).tolist())
            # All diagnostics below reuse this trajectory; no second rollout.
            with torch.no_grad():
                previews = {key: [] for key in ("full_forward", "full_reverse", "student_token_logp", "teacher_token_logp")}
                for start in range(0, len(answer), 32):
                    sl = slice(start, start + 32)
                    a = (student[sl].float() / o["temperature"]).log_softmax(-1)
                    b = (teacher[sl].float() / o["temperature"]).log_softmax(-1).to(a.device)
                    previews["full_forward"].extend((b.exp() * (b - a)).sum(-1).tolist())
                    previews["full_reverse"].extend((a.exp() * (a - b)).sum(-1).tolist())
                    previews["student_token_logp"].extend(a.gather(-1, targets[sl, None]).flatten().tolist())
                    previews["teacher_token_logp"].extend(b.gather(-1, targets[sl, None]).flatten().tolist())
                info["comparison"] = previews
                if behavior is not None:
                    info["rollout_token_logp"] = behavior.tolist()
        return loss.mean(), info

    def save(self, path, job, db):
        import torch
        stage = path.with_name(path.name + ".partial")
        stage.mkdir(parents=True)
        self.student.save_pretrained(stage / "adapter", safe_serialization=True)
        if self.ema_pairs:
            self.teacher.save_pretrained(stage / "ema", safe_serialization=True)
        torch.save(dict(step=self.step, optimizer=self.optim.state_dict(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.student_device.type == "cuda" else []),
                   stage / "training.pt")
        cfg = self.cfg
        adapter = self.student.peft_config["default"]
        record = dict(job_id=job["id"], step=self.step, path=str(path), format="distill_peft_v1", world_size=1,
                      finetune="lora", model_id=cfg["model_id"], base_model_id=cfg["student_model"]["base_id"],
                      teacher_model_id=cfg["teacher_model"]["id"], dataset_version_id=cfg["dataset_version_id"],
                      lora_rank=adapter.r, lora_alpha=adapter.lora_alpha, resumable=True)
        (stage / "verl_api_complete.json").write_text(json.dumps(record))
        stage.rename(path)
        cid = "ckpt_%s_%d" % (job["id"], self.step)
        db.add("checkpoint", record, id=cid)
        db.emit(job["id"], "checkpoint", {"checkpoint_id": cid, **record})
        return cid


def run(db, job, tokenizer, devices):
    """The supervisor holds both GPU locks for this worker's complete lifetime."""
    import pyarrow.parquet as pq
    import torch
    cfg = job["training_config"]["resolved_config"]
    dv = db.get(cfg["dataset_version_id"], "dataset_version")
    train = pq.read_table(Path(dv["path"]) / "train.parquet", memory_map=True)
    def row(index):
        return train.slice(index, 1).to_pylist()[0]
    resume = Path(db.get(job["resumed_from"], "checkpoint")["path"]) if job.get("resumed_from") else None
    trainer = LocalTrainer(cfg, tokenizer, devices, resume)
    if job["job_type"] == "distill_dry_run":
        sample = job["dry_run"]
        loss, info = trainer.example(row(sample["sample_index"]), sample["fixed_response"], True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainer.params, float("inf"), error_if_nonfinite=True)
        return {**info, "loss": loss.item(), "student_grad_norm": norm.item(), "optimizer_steps": 0,
                "preset_id": cfg["preset_id"], "objective": cfg["objective"]}
    batch_size = cfg["train_batch_size"]
    steps_epoch = math.ceil(len(train) / batch_size)
    steps = min(cfg["epochs"] * steps_epoch, cfg["max_steps"] or cfg["epochs"] * steps_epoch)
    started = time.monotonic()
    cks = []
    order = []
    current_epoch = None
    while trainer.step < steps:
        epoch, batch_index = divmod(trainer.step, steps_epoch)
        if current_epoch != epoch:
            order = list(range(len(train)))
            random.Random(cfg["seed"] + epoch).shuffle(order)
            current_epoch = epoch
        indices = order[batch_index * batch_size:(batch_index + 1) * batch_size]
        tick = time.monotonic()
        trainer.optim.zero_grad(set_to_none=True)
        samples, avg_loss = [], 0.0
        for index in indices:
            loss, info = trainer.example(row(index))
            (loss / len(indices)).backward()
            avg_loss += loss.detach().item() / len(indices)
            samples.append(info)
        norm = torch.nn.utils.clip_grad_norm_(trainer.params, 1.0, error_if_nonfinite=True)
        trainer.optim.step()
        with torch.no_grad():
            for param, shadow in trainer.ema_pairs:
                shadow.lerp_(param.to(shadow.device, dtype=shadow.dtype), cfg["teacher"]["ema_alpha"])
        trainer.step += 1
        wall = time.monotonic() - tick
        tokens = sum(s["tokens"] for s in samples)
        summary = dict(loss=avg_loss, grad_norm=norm.item(), learning_rate=cfg["learning_rate"],
                       epoch=trainer.step / steps_epoch, tokens_per_second=tokens / wall, step_seconds=wall,
                       validation_loss=None)
        metrics = dict(objective_value=sum(s["objective_value"] for s in samples) / len(samples),
                       response_tokens=tokens, length_limit_rate=sum(s["at_length_limit"] for s in samples)/len(samples),
                       rollout_policy_step=trainer.step-1)
        if cfg["objective"]["estimator"] == "top_k":
            for key in ("student_topk_mass", "teacher_topk_mass"):
                metrics[key] = sum(sample[key] * sample["tokens"] for sample in samples) / tokens
        elapsed = time.monotonic() - started
        db.emit(job["id"], "metric", dict(step=trainer.step, elapsed_seconds=elapsed, metrics=metrics, summary=summary))
        db.update(job["id"], progress=dict(step=trainer.step, total_steps=steps, last_metrics=summary,
                                          elapsed_seconds=elapsed))
        message = f"distill step {trainer.step}/{steps}, loss={avg_loss:.6g}, tokens={tokens}"
        print(message, flush=True)
        db.emit(job["id"], "log", {"text": message + "\n"})
        if trainer.step == steps or (cfg["save_freq"] > 0 and trainer.step % cfg["save_freq"] == 0):
            cks.append(trainer.save(Path(job["output_dir"]) / f"global_step_{trainer.step}", job, db))
    return {"checkpoint_ids": cks, "output_dir": job["output_dir"]}


def contract():
    config = dict(task_type="distill", dataset_version_id="<prepare.result.dataset_version_id>",
                  preset_id="opcd_system", preset_version=1, model_id="base", gpu_ids=[0, 1],
                  objective={"k": 64}, rollout={"max_new_tokens": 64}, max_steps=2)
    sample = dict(student_messages=[dict(role="user", content="维护模式多久自动退出？")],
                  teacher_context="本版本维护模式在 17 分钟后自动退出。", source_id="manual-01")
    base = "/api/v1"
    return {
        "schema_defaults": "请求 schema 描述字段类型和边界；算法默认值取选定预设，其他默认值取请求模型。",
        "title": "蒸馏训练接口 · 前端与 code agent 调用规范", "version": 1,
        "auth": "本 spec、/api-spec、/openapi.json 公开。其他端点使用 Authorization: Bearer <KEY>。",
        "backend": "local_transformers 在现有 verl 服务的隔离 worker 内执行同步 BF16 LoRA。首卡运行学生；"
                   "可选第二卡运行教师，单卡配置同时容纳两者。GPU UUID 对应关系见 validate。师生共享词表 ID，各自使用对应的聊天模板。",
        "workflow": [
            ["GET", base + "/distill/capabilities", "返回 available/reasons/versions、每项预设状态。模型实际可用性通过试算确认。"],
            ["GET", base + "/distill/presets", "按 preset_id 索引的版本化配置。source 为论文或作者实现。"],
            ["POST", base + "/datasets", {"name": "维护手册", "task_type": "distill"}, "200；取 id。"],
            ["GET", base + "/models", "各模型 ID 与 model_kind/base_model_id。通过 /models/register 可登记独立本地教师。"],
            ["POST", base + "/datasets/{id}/samples", {"samples": [sample]}, "200；也支持总规范中的 upload/import。"],
            ["POST", base + "/datasets/{id}/prepare", {"model_id": "base", "max_length": 1024, "validation_ratio": 0},
             "202；轮询准备任务，成功后取 result.dataset_version_id。按 source_id 分组；max_length 限制提示长度，回答另设预算。"],
            ["GET", base + "/dataset-versions/{id}/preview?split=train", "检查学生输入和每行教师材料；回答将在训练时生成。"],
            ["POST", base + "/jobs/validate", config, "200；返回 resolved_config、gpu_uuids、warnings、config_sha256 和同配置成功试算的 verified_dry_run_id（无则 null）。"],
            ["POST", base + "/distill/dry-run", {"config": config, "sample_index": 0, "fixed_response": "17 分钟。"},
             "202；与训练共用 GPU 队列。可省略 fixed_response 由学生采样。成功后读取 result。"],
            ["POST", base + "/jobs", config, "202；返回 job，job_type=train。提交与校验使用相同的配置解析。"],
            ["GET", base + "/jobs/{id}", "轮询到 succeeded/failed/cancelled/interrupted。成功时 result.checkpoint_ids 列出本次保存项。"],
            ["GET", base + "/jobs/{id}/metrics?after=0", "使用 next_after 继续取指标。logs 使用 byte offset。"],
            ["GET", base + "/jobs/{id}/events?after=0", "带 Bearer 的 fetch SSE。支持 Last-Event-ID；reset 后补拉 metrics/logs。"],
            ["POST", base + "/jobs/{id}/cancel", "取消排队或运行中的任务。最近完整检查点继续可用。"],
            ["POST", base + "/jobs/{id}/resume", {"checkpoint_id": "<ckpt_id>", "additional_epochs": 1},
             "从已结束任务的完整检查点恢复。总 epochs 追加、清除步数上限。恢复 adapter、优化器、随机数、步数及 EMA。"],
            ["POST", base + "/exports", {"checkpoint_id": "<ckpt_id>", "name": "维护手册模型", "format": "merged"},
             "202；成功后取 result.model_id。auto/adapter 导出 PEFT，merged 导出可独立加载的 HF 模型。下一轮事实写入用新模型 ID。"],
        ],
        "field_rules": [
            "请求中显式填写的 teacher/objective 子字段覆盖选定预设；未填写的字段继承预设。不要用 OpenAPI schema 的所有技术默认值填满表单再提交。",
            "student_at_job_start 取本轮起点（包括已有 adapter）。registered_model 需要 teacher.model_id。冻结教师独立加载。live 模式共享当步学生权重，需要单卡。",
            "EMA 每步 shadow ← (1−ema_alpha)×shadow + ema_alpha×student，冻结底座，仅更新 LoRA 可训练参数。切离 EMA 时显式清空 ema_alpha。",
            "same 模式沿用学生输入；system 将任务或样本材料加入 system；demonstration 把示例加入最后一个 user 消息。材料优先级为 teacher.context_text、样本 teacher_context。",
            "direction=forward 表示 KL(T||S)，reverse 表示 KL(S||T)。温度分别控制 rollout 和目标分布；目标温度同时作用于师生 logits。",
            "full_vocab 对全词表精确求和。top_k 要求 k、support 和 tail；truncate 保留原概率截断求和（可为负），renormalize 在所选集合重归一化，bucket 添加其他词总概率。",
            "sampled_token 需要 reverse、policy_gradient、temperature=1、rollout.top_p=1、rollout.top_k=0。优势为 log T−log S_rollout，停止优势梯度。每批只做一次策略更新。",
            "从 top_k 预设切到 full_vocab 时将 k/support/tail 显式传 null；从 sampled_token 切换还需改 update_rule。日志和已保存配置保留真实算子。",
            "train_batch_size 是每次优化的样本数，每条样本按有效回答 token 取平均，再对本批样本平均。仅回答部分参与损失。epochs 顺序按种子打乱，max_steps 是上限。",
            "LoRA 学生可以从已有 adapter 继续，此时继承其 r/alpha/target_modules。验证集保留供预览；本后端训练曲线来自 train 分区。",
        ],
        "responses": {
            "validate": {"resolved_config": {"backend": "local_transformers", "teacher_scores": "student_selected_ids",
                "overrides_from_recipe": {"objective": {"k": 64}}, "gpu_roles": {"student": "GPU-…", "teacher": "GPU-…"}},
                "gpu_uuids": ["GPU-…", "GPU-…"], "config_sha256": "<hash>", "verified_dry_run_id": None, "warnings": []},
            "dry_run_result": "student_prompt、teacher_prompt、各自的 response_start（token 偏移）、response_ids、"
                "per_token_loss/value、student_grad_norm、optimizer_steps=0；comparison 含同一轨迹的全词表双向 KL 和师生采样词 log-prob。top-k 附 support_preview，最多展示前32位置各16个ID。"
                "sampled_token 固定回答时用当前策略分数作基线，属于诊断。完整生成、评分、反向时可能出现模型或容量错误。",
            "metrics": "summary.loss 为实际反向的标量。metrics.objective_value 为分布目标或采样 log S−log T；"
                "策略梯度 surrogate、截断项和单样本 log-ratio 都可能为负。另有 response_tokens、length_limit_rate、rollout_policy_step。"
                "top-k 的 student_topk_mass、teacher_topk_mass 是双方对同一所选集合分配的原始概率质量，按回答 token 平均。",
            "errors": {"422": {"error": {"code": "INVALID_DISTILL_CONFIG", "message": "配置原因",
                                         "details": {"field": "objective.update_rule"}}},
                       "schema": "422 VALIDATION_ERROR 的 details 为 Pydantic 错误列表（loc 定位字段）。",
                       "other": "401 鉴权、404 ID、409 资源/状态冲突、503 依赖或 GPU。异步失败见 job.error 和 logs。"},
        },
        "presets": catalog(), "sample_schema": Sample.model_json_schema(),
        "request_schema": DistillRequest.model_json_schema(), "dry_run_schema": DryRun.model_json_schema(),
    }


def markdown(doc):
    lines = ["# " + doc["title"], doc["auth"], doc["backend"], "## 调用顺序"]
    for method, path, *body in doc["workflow"]:
        lines += [f"### {method} {path}", body[-1]]
        if len(body) == 2:
            lines += ["```json\n" + json.dumps(body[0], ensure_ascii=False, indent=2) + "\n```"]
    lines += ["## 配置规则", "\n".join("- " + rule for rule in doc["field_rules"])]
    for key, title in (("responses", "返回值与错误"), ("presets", "预设目录"),
                       ("sample_schema", "样本字段"), ("request_schema", "训练请求字段"),
                       ("dry_run_schema", "试算字段")):
        lines += ["## " + title, "```json\n" + json.dumps(doc[key], ensure_ascii=False, indent=2) + "\n```"]
    return "\n\n".join(lines) + "\n"
