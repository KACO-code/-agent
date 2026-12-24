const $ = (id) => document.getElementById(id);
const storageKey = "zhiyin-recruitment-ui-v2";
const legacyStorageKey = "zhiyin-recruitment-workspace-v1";
let workspace = { jobs: [], candidates: [], runs: [], batches: [], todos: [] };
let filter = "all";
let running = false;
let editingCandidateId = null;
let editingJobId = null;
let editingQuestionId = null;
let importedBlocks = null;
let selectedRunId = null;
let selectedBatchCandidates = new Set();
let view = "board";
let confirmationTarget = null;
let resumeTargetRunId = null;
let completedProgressTimer = null;
let completedProgressRunId = null;
let completedProgressUntil = 0;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, className, action) {
  const control = element("button", className, text);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => null);
  if (!response.ok || payload === null) {
    throw new Error(typeof payload?.detail === "string" ? payload.detail : "请求失败，请检查输入后重试。");
  }
  return payload;
}

function jsonOptions(method, body) {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function notice(message = "", error = false) {
  $("notice").textContent = message;
  $("notice").dataset.error = String(error);
  $("notice").hidden = !message;
}

function savePreferences() {
  localStorage.setItem(storageKey, JSON.stringify({
    jobId: workspace.jobId,
    candidateId: workspace.candidateId,
    selectedRunId,
    view,
  }));
}

function readPreferences() {
  try {
    return JSON.parse(localStorage.getItem(storageKey)) || {};
  } catch {
    return {};
  }
}

function activeJob() {
  return workspace.jobs.find((job) => job.id === workspace.jobId);
}

function activeCandidate() {
  return workspace.candidates.find((candidate) => candidate.id === workspace.candidateId);
}

function reviewFromRun(run) {
  const report = run.report;
  return {
    runId: run.id,
    jobId: run.job_id,
    candidateId: run.candidate_id,
    jobVersion: run.job_version,
    resumeVersion: run.resume_version,
    report,
    questions: report.questions || [],
    blocks: report.resume_snapshot?.blocks || activeCandidate()?.blocks || [],
    receipt: report.closure_receipt || null,
    revision: report.revision || 1,
  };
}

function activeReview() {
  const selected = workspace.runs.find((run) => run.id === selectedRunId && run.report);
  if (selected) return reviewFromRun(selected);
  const job = activeJob();
  const candidate = activeCandidate();
  if (!job || !candidate) return null;
  const run = workspace.runs.find((item) => item.job_id === job.id &&
    item.candidate_id === candidate.id && item.report);
  return run ? reviewFromRun(run) : null;
}

function isStale(review) {
  const job = workspace.jobs.find((item) => item.id === review?.jobId);
  const candidate = workspace.candidates.find((item) => item.id === review?.candidateId);
  return !job || !candidate || job.active_version !== review.jobVersion ||
    candidate.active_version !== review.resumeVersion;
}

function setView(next) {
  view = next;
  $("board-view").hidden = next !== "board";
  $("workspace-detail").hidden = next !== "detail";
  $("show-board").setAttribute("aria-pressed", String(next === "board"));
  $("show-detail").setAttribute("aria-pressed", String(next === "detail"));
  savePreferences();
}

function sourceLocation(source) {
  return (source.page ? "第 " + source.page + " 页，" : "") + "第 " + source.line + " 行";
}

function citationById(review, citationId) {
  let lineNumber = 0;
  for (const block of review.blocks) {
    const textLines = block.text.split(/\r\n|[\n\r]/);
    for (let index = 0; index < textLines.length; index += 1) {
      const text = textLines[index];
      if (!text.trim()) continue;
      lineNumber += 1;
      const id = "CV-" + String(lineNumber).padStart(3, "0");
      if (id === citationId) return { id, page: block.page, line: index + 1, text };
    }
  }
  return null;
}

function openSource(review, citation) {
  const lines = [];
  for (const block of review.blocks) {
    block.text.split(/\r\n|[\n\r]/).forEach((text, index) => {
      if (!text.trim()) return;
      const key = "CV-" + String(lines.length + 1).padStart(3, "0");
      const row = element("div", "source-line");
      row.dataset.source = key;
      row.append(
        element("small", "", sourceLocation({ page: block.page, line: index + 1 })),
        key === citation.id ? element("mark", "", text) : element("span", "", text),
      );
      lines.push(row);
    });
  }
  $("source-meta").textContent = sourceLocation(citation) + " · " + citation.id;
  $("source-lines").replaceChildren(...lines);
  $("source-dialog").showModal();
  lines.find((line) => line.dataset.source === citation.id)?.scrollIntoView({ block: "center" });
}

function renderJobs() {
  $("job-select").replaceChildren(...workspace.jobs.map((job) => {
    const option = element("option", "", job.name);
    option.value = job.id;
    return option;
  }));
  if (workspace.jobs.some((item) => item.id === workspace.jobId)) $("job-select").value = workspace.jobId;
}

function latestRunFor(jobId, candidateId) {
  return workspace.runs.find((run) => run.job_id === jobId && run.candidate_id === candidateId);
}

function runStatusLabel(run, job, candidate) {
  if (!run) return "待核验";
  if (run.job_version !== job.active_version || run.resume_version !== candidate.active_version) return "材料已更新";
  if (run.status === "running") {
    const active = [...(run.events || [])].reverse().find((event) =>
      event.event === "agent_start" ||
      (event.event === "mcp_progress" && event.payload?.state === "running"));
    return active?.payload?.agent ? "正在：" + active.payload.agent : "正在核验";
  }
  return ({
    queued: "排队中",
    running: "正在核验",
    completed: run.report?.closure_receipt ? "已确认" : "已完成",
    needs_review: "待人工复核",
    failed: "运行失败",
  })[run.status] || run.status;
}

function renderCandidates() {
  const job = activeJob();
  $("candidate-count").textContent = workspace.candidates.length + " 位";
  if (!job) {
    $("candidate-list").replaceChildren(element("p", "empty", "先创建一个岗位，再导入候选人。"));
    return;
  }
  const controls = workspace.candidates.map((candidate) => {
    const run = latestRunFor(job.id, candidate.id);
    const control = button("", "candidate", () => {
      workspace.candidateId = candidate.id;
      selectedRunId = run?.id || null;
      setView("detail");
      render();
    });
    control.setAttribute("aria-pressed", String(candidate.id === workspace.candidateId));
    control.dataset.candidate = candidate.id;
    const avatar = element("span", "avatar", candidate.sample ? candidate.name.slice(-1) : [...candidate.name][0]);
    avatar.setAttribute("aria-hidden", "true");
    const label = element("span");
    label.append(element("strong", "", candidate.name), element("small", "", runStatusLabel(run, job, candidate)));
    control.append(avatar, label);
    return control;
  });
  $("candidate-list").replaceChildren(...controls);
}

function selectFilter(value) {
  filter = value;
  for (const control of $("filter-bar").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.filter === filter));
  }
}

function jumpToRequirement(id, doubtId = null) {
  selectFilter("all");
  renderEvidence();
  const target = doubtId ? $("doubt-" + doubtId) : $("requirement-" + id);
  target?.focus({ preventScroll: true });
  target?.scrollIntoView({ block: "center" });
}

function renderReportContext(review) {
  const panel = $("report-context");
  panel.hidden = !review;
  if (!review) {
    panel.replaceChildren();
    return;
  }
  const profile = element("section");
  profile.append(element("h3", "", "简历档案"));
  const facts = review.report.candidate_profile || [];
  if (!facts.length) {
    profile.append(element("p", "", "当前报告没有结构化档案。"));
  } else {
    const list = element("ul");
    for (const fact of facts.slice(0, 8)) {
      const row = element("li", "", fact.field + " · " + fact.value);
      for (const id of fact.citation_ids || []) {
        const citation = citationById(review, id);
        if (citation) row.append(" ", button(id, "button text-button", () => openSource(review, citation)));
      }
      list.append(row);
    }
    profile.append(list);
  }
  const scoring = element("section");
  const overall = review.report.overall_match_score == null
    ? "未定" : review.report.overall_match_score + " 分";
  scoring.append(element("h3", "", "匹配评分"));
  scoring.append(element("p", "scoreline",
    overall + " · 覆盖率 " + Math.round((review.report.score_coverage || 0) * 100) + "%"));
  const scores = review.report.match_scores || [];
  if (scores.length) {
    const list = element("ul");
    for (const score of scores) {
      list.append(element("li", "", score.requirement_id + " · " +
        (score.score == null ? "待评估" : score.score + " 分") + " · " + score.band));
    }
    scoring.append(list);
  }
  panel.replaceChildren(profile, scoring);
}

function renderClosureSummary(review) {
  const panel = $("closure-summary");
  const summary = review?.report.closure_summary;
  panel.hidden = !summary?.text;
  if (!summary?.text) {
    panel.replaceChildren();
    return;
  }
  const content = [
    element("h3", "", "核验摘要"),
    element("p", "", summary.text),
    element("span", "badge", isStale(review) ? "旧版报告" : review.receipt ? "已确认" : summary.status || "待人工确认"),
  ];
  const citations = (summary.citation_ids || []).map((id) => citationById(review, id)).filter(Boolean);
  const known = new Set(review.report.evidence.map((item) => item.requirement.id));
  const links = element("div", "summary-citations");
  for (const id of (summary.requirement_ids || []).filter((value) => known.has(value))) {
    links.append(button("岗位要求 · " + id, "button text-button", () => jumpToRequirement(id)));
  }
  for (const citation of citations) {
    links.append(button("查看原文 · " + citation.id, "button text-button", () => openSource(review, citation)));
  }
  if (links.childElementCount) content.push(links);
  panel.replaceChildren(...content);
}

function currentRunningRun() {
  const byId = workspace.runs.find((run) => run.id === selectedRunId);
  if (byId && ["queued", "running"].includes(byId.status)) return byId;
  if (byId && ["failed", "needs_review"].includes(byId.status)) {
    const hasNewerReport = workspace.runs.some((run) => run.report &&
      run.job_id === byId.job_id && run.candidate_id === byId.candidate_id &&
      run.created_at > byId.created_at);
    if (!hasNewerReport) return byId;
  }
  if (byId?.status === "completed") {
    if (completedProgressRunId !== byId.id) {
      completedProgressRunId = byId.id;
      completedProgressUntil = Date.now() + 1800;
    }
    if (Date.now() < completedProgressUntil) return byId;
  }
  return workspace.runs.find((run) =>
    run.job_id === workspace.jobId && run.candidate_id === workspace.candidateId &&
    ["queued", "running"].includes(run.status));
}

function renderRunProgress() {
  const panel = $("run-progress");
  const run = currentRunningRun();
  if (!run) {
    panel.hidden = true;
    panel.replaceChildren();
    return;
  }

  const failed = run.status === "failed" || run.status === "needs_review";
  const completed = run.status === "completed";
  const entries = new Map();
  for (const event of run.events || []) {
    const payload = event.payload || {};
    if (!["agent_start", "agent_complete", "mcp_progress"].includes(event.event)) continue;
    const taskKey = payload.task_id || (payload.requirement_id
      ? "mcp-" + payload.requirement_id : payload.node || payload.agent);
    const existing = entries.get(taskKey) || {
      agent: payload.agent || payload.node || "工作流",
      detail: payload.detail || "",
      state: "running",
      elapsed: null,
      tokens: null,
    };
    existing.agent = payload.agent || existing.agent;
    existing.detail = payload.detail || existing.detail;
    if (event.event === "agent_complete" || payload.state === "completed") {
      existing.state = "completed";
      existing.elapsed = payload.elapsed_ms ?? null;
      existing.tokens = payload.tokens ?? null;
    } else {
      existing.state = "running";
    }
    entries.set(taskKey, existing);
  }

  panel.hidden = false;
  const heading = element("div", "run-progress-head");
  const title = element("div");
  title.append(
    element("strong", "", failed ? "本次运行需要处理" : completed ? "本次核验完成" : "正在运行招聘核验"),
    element("p", "", "执行状态来自当前运行事件"),
  );
  const state = element("span", "run-progress-state",
    failed ? "待处理" : completed ? "已完成" : "实时运行");
  state.dataset.state = failed ? "failed" : completed ? "completed" : "running";
  heading.append(title, state);

  const timeline = element("ol", "run-timeline");
  for (const [key, item] of entries) {
    const row = element("li", "run-timeline-item");
    row.dataset.state = item.state;
    const marker = element("span", "run-marker");
    marker.setAttribute("aria-hidden", "true");
    const content = element("div", "run-step-content");
    const label = element("div", "run-step-label");
    label.append(
      element("strong", "", item.agent),
      element("span", "run-step-state", item.state === "completed" ? "已完成" : "进行中"),
    );
    const detail = element("p", "run-step-detail", item.detail);
    const metadata = [];
    if (item.elapsed != null) metadata.push(item.elapsed + " ms");
    if (item.tokens != null) metadata.push(item.tokens + " Token");
    if (metadata.length) detail.append(" · " + metadata.join(" · "));
    content.append(label, detail);
    row.append(marker, content);
    row.dataset.key = key;
    timeline.append(row);
  }
  if (entries.size === 0 && run.status === "queued") {
    timeline.append(element("li", "run-progress-placeholder", "已排队，准备启动 MCP 和 Agent 流程…"));
  }

  const footer = element("p", "run-progress-footer",
    failed ? (run.error || "已有结果已保留，可从岗位看板处理或重试。") :
      completed ? "报告已保存，正在显示最新证据和核验结果。" :
      run.status === "queued" ? "运行已排队，等待可用工作线程。" :
      "原有报告保留在下方，阶段完成后会自动切换到最新报告。");
  panel.replaceChildren(heading, timeline, footer);
  if (completed && completedProgressRunId === run.id) {
    if (completedProgressTimer !== null) clearTimeout(completedProgressTimer);
    const completedRunId = run.id;
    const remaining = Math.max(0, completedProgressUntil - Date.now());
    completedProgressTimer = setTimeout(() => {
      completedProgressTimer = null;
      if (selectedRunId === completedRunId) renderRunProgress();
    }, remaining);
  }
}

function renderEvidence() {
  renderRunProgress();
  const job = activeJob();
  const candidate = activeCandidate();
  const review = activeReview();
  $("evidence-meta").textContent = job && candidate ? job.name + " · " + candidate.name : "";
  renderReportContext(review);
  renderClosureSummary(review);
  $("filter-bar").hidden = !review;
  $("requirement-count").textContent = review ? review.report.evidence.length + " 条" : "";
  $("trace-panel").replaceChildren();
  const content = $("evidence-list");
  if (!review) {
    content.replaceChildren(element("p", "empty", "点击「开始核验」，查看岗位要求的原文依据和面试准备。"));
    return;
  }
  if (isStale(review)) $("evidence-meta").textContent += " · 当前材料已更新，正在查看历史版本";
  const rows = review.report.evidence.filter((entry) => filter === "all" || entry.status === filter);
  const doubts = new Map((review.report.doubts || []).map((item) => [item.requirement_id, item]));
  const cards = rows.map((entry) => {
    const row = element("article", "evidence-row");
    row.id = "requirement-" + entry.requirement.id;
    row.tabIndex = -1;
    const title = element("div", "requirement");
    const status = element("span", "badge", entry.status);
    status.dataset.status = entry.status;
    title.append(element("span", "req-id", entry.requirement.id),
      element("h3", "", entry.requirement.text), status);
    row.append(title, element("p", "reason", entry.reason));
    for (const citation of entry.citations) {
      const quote = element("blockquote", "citation", citation.text);
      quote.append(button("查看原文 · " + sourceLocation(citation), "button text-button",
        () => openSource(review, citation)));
      row.append(quote);
    }
    const doubt = doubts.get(entry.requirement.id);
    if (doubt) {
      const note = element("div", "doubt-note");
      note.id = "doubt-" + doubt.id;
      note.tabIndex = -1;
      note.append(element("strong", "", "核验疑点 · " + doubt.id), element("p", "", doubt.reason));
      for (const id of doubt.citation_ids || []) {
        const citation = citationById(review, id);
        if (citation) note.append(button("查看依据 · " + id, "button text-button",
          () => openSource(review, citation)));
      }
      row.append(note);
    }
    return row;
  });
  content.replaceChildren(...(cards.length ? cards : [element("p", "empty", "当前筛选没有对应条目。")]));
  const trace = element("details", "trace");
  trace.append(element("summary", "", review.report.mode === "model" ? "运行记录 · 真实模型" : "运行记录 · 本地规则"));
  const steps = element("ol");
  for (const step of review.report.trace) {
    const usage = step.tokens == null ? "" : " · " + step.tokens + " Token";
    steps.append(element("li", "", step.step + " · " + step.detail + " · " + step.elapsed_ms + " ms" + usage));
  }
  trace.append(steps);
  $("trace-panel").append(trace);
}

async function updateReport(review, questions) {
  const report = await request("/api/runs/" + review.runId + "/report", jsonOptions("PUT", {
    revision: review.revision,
    questions,
  }));
  selectedRunId = review.runId;
  const run = workspace.runs.find((item) => item.id === review.runId);
  if (run) run.report = report;
  editingQuestionId = null;
  await refreshWorkspace();
}

function renderQuestions() {
  const review = activeReview();
  const list = $("question-list");
  $("question-count").textContent = review ? review.questions.length + " 道" : "";
  $("outline-actions").hidden = !review;
  const outdated = review && isStale(review);
  const receipt = review?.receipt;
  const meta = $("outline-meta");
  meta.textContent = review ? "每道问题都链接到一条岗位疑点。" : "核验后显示问题与待确认项。";
  if (outdated) meta.textContent = "材料已更新，当前报告保留为历史版本。";
  else if (receipt) meta.textContent = "已确认 · " + receipt.confirmed_by + " · " +
    new Date(receipt.confirmed_at).toLocaleString();
  else if (review) meta.textContent = "待 HR 确认。修改提纲后会生成新修订。";
  $("confirm-outline").disabled = !review || Boolean(outdated) || !review.report.closure_summary?.text ||
    editingQuestionId !== null;
  $("confirm-outline").textContent = receipt ? "导出提纲" : "确认并导出";
  $("export-receipt").hidden = !receipt || Boolean(outdated) || editingQuestionId !== null;
  if (!review?.questions.length) {
    list.replaceChildren(element("p", "empty", review ? "当前没有待核实问题。" : "选择候选人并运行核验。"));
    return;
  }
  const cards = review.questions.map((item) => {
    const card = element("article", "question");
    const title = element("div", "question-top");
    title.append(button(item.requirement_id + " · 对应要求", "button text-button",
      () => jumpToRequirement(item.requirement_id)));
    const doubt = review.report.doubts?.find((entry) =>
      entry.id === item.doubt_id && entry.requirement_id === item.requirement_id);
    if (doubt) title.append(button("查看疑点 · " + doubt.id, "button text-button",
      () => jumpToRequirement(item.requirement_id, doubt.id)));
    card.append(title);
    if (editingQuestionId === item.requirement_id) {
      const form = element("form");
      const input = element("textarea");
      input.value = item.question;
      input.required = true;
      input.maxLength = 350;
      input.setAttribute("aria-label", "编辑 " + item.requirement_id + " 的追问");
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        try {
          await updateReport(review, review.questions.map((question) =>
            question === item ? { ...item, question: input.value.trim() } : question));
          render();
        } catch (error) {
          notice(error.message, true);
        }
      });
      const actions = element("div", "question-tools");
      const save = element("button", "button primary", "保存");
      save.type = "submit";
      actions.append(button("取消", "button text-button", () => {
        editingQuestionId = null;
        renderQuestions();
      }), save);
      form.append(input, actions);
      card.append(form);
    } else {
      card.append(element("p", "", item.question), element("p", "hint", "核验目标：" + item.focus));
      const actions = element("div", "question-tools");
      actions.append(button("编辑", "button text-button", () => {
        editingQuestionId = item.requirement_id;
        renderQuestions();
        $("question-list").querySelector("textarea")?.focus();
      }), button("删除", "button text-button", async () => {
        try {
          await updateReport(review, review.questions.filter((question) => question !== item));
          render();
        } catch (error) {
          notice(error.message, true);
        }
      }));
      card.append(actions);
    }
    return card;
  });
  list.replaceChildren(...cards);
}

function openRun(run) {
  workspace.jobId = run.job_id;
  workspace.candidateId = run.candidate_id;
  selectedRunId = run.id;
  setView("detail");
  render();
}

function renderBoard() {
  const job = activeJob();
  if (!job) return;
  $("board-job-title").textContent = job.name;
  $("board-job-meta").textContent = "JD v" + job.active_version + " · " +
    job.jd.split(/\n/).filter(Boolean).length + " 条要求";
  $("board-candidate-count").textContent = workspace.candidates.length + " 位";
  const runs = workspace.runs.filter((run) => run.job_id === job.id);
  const latest = workspace.candidates.map((candidate) =>
    runs.find((run) => run.candidate_id === candidate.id)).filter(Boolean);
  const complete = latest.filter((run) => run.status === "completed" &&
    run.job_version === job.active_version &&
    workspace.candidates.find((candidate) => candidate.id === run.candidate_id)?.active_version === run.resume_version);
  const pending = latest.filter((run) =>
    ["queued", "running", "failed", "needs_review"].includes(run.status) ||
    run.job_version !== job.active_version).length;
  const scores = complete.map((run) => run.report?.overall_match_score).filter((value) => value != null);
  $("metric-candidates").textContent = workspace.candidates.length;
  $("metric-complete").textContent = complete.length;
  $("metric-pending").textContent = pending;
  $("metric-score").textContent = scores.length
    ? Math.round(scores.reduce((total, value) => total + value, 0) / scores.length) : "—";
  $("candidate-picks").replaceChildren(...workspace.candidates.map((candidate) => {
    const label = element("label", "candidate-pick");
    const check = element("input");
    check.type = "checkbox";
    check.checked = selectedBatchCandidates.has(candidate.id);
    check.addEventListener("change", () => {
      if (check.checked) selectedBatchCandidates.add(candidate.id);
      else selectedBatchCandidates.delete(candidate.id);
      renderRunControls();
    });
    label.append(check, element("span", "", candidate.name));
    return label;
  }));
  const rows = runs.slice(0, 20).map((run) => {
    const candidate = workspace.candidates.find((item) => item.id === run.candidate_id);
    const row = element("div", "run-row");
    const identity = element("span", "run-identity");
    identity.append(element("strong", "", candidate?.name || "候选人"),
      element("small", "", "尝试 " + run.attempt + " · " + new Date(run.created_at).toLocaleString()));
    const status = element("span", "run-status", runStatusLabel(run, job, candidate || { active_version: -1 }));
    status.dataset.status = run.status;
    row.append(identity, status, element("strong", "run-score",
      run.report?.overall_match_score == null ? "—" : run.report.overall_match_score + " 分"));
    row.append(button("打开", "button text-button", () => openRun(run)));
    if (run.status === "failed" || run.status === "needs_review") {
      row.append(button("重试", "button text-button", () => retryRun(run.id)));
    }
    return row;
  });
  $("board-runs").replaceChildren(...(rows.length ? rows :
    [element("p", "empty", "选择候选人后运行核验，进度和评分会显示在这里。")]));
  const todos = workspace.todos.filter((todo) =>
    workspace.runs.find((run) => run.id === todo.run_id)?.job_id === job.id);
  $("todo-count").textContent = todos.length ? todos.length + " 项" : "";
  $("todo-list").replaceChildren(...(todos.length ? todos.map((todo) => {
    const row = element("article", "todo-row");
    row.append(element("strong", "", todo.title), element("p", "", todo.detail));
    const run = workspace.runs.find((item) => item.id === todo.run_id);
    row.append(button("打开运行", "button text-button", () => {
      if (run) openRun(run);
    }));
    if (run?.resume_available) {
      row.append(button("补充信息并恢复", "button text-button", () => showResumeRun(run.id)));
    }
    row.append(button("标记处理完成", "button text-button", async () => {
      try {
        await request("/api/todos/" + todo.id + "/close", jsonOptions("POST", { note: "由 HR 在工作台处理。" }));
        await refreshWorkspace();
        render();
      } catch (error) {
        notice(error.message, true);
      }
    }));
    return row;
  }) : [element("p", "empty", "当前岗位没有待处理任务。")]));
}

function showResumeRun(runId) {
  resumeTargetRunId = runId;
  $("resume-run-context").value = "";
  $("resume-run-dialog").showModal();
}

async function resumeRun(runId, context) {
  try {
    running = true;
    renderRunControls();
    const run = await request("/api/runs/" + runId + "/resume", jsonOptions("POST", { context }));
    selectedRunId = run.id;
    upsertRun(run);
    setView("detail");
    render();
    const finished = await pollRun(run.id);
    await refreshWorkspace();
    render();
    notice(finished.status === "completed" ? "人工补充已提交，核验已恢复完成。" :
      finished.error || "核验再次进入人工待办。", finished.status !== "completed");
  } catch (error) {
    notice(error.message, true);
  } finally {
    running = false;
    renderRunControls();
  }
}

function renderRunControls() {
  $("run-review").disabled = running || !activeJob() || !activeCandidate();
  $("run-batch").disabled = running || selectedBatchCandidates.size === 0;
  for (const id of ["edit-jd", "edit-resume", "add-candidate", "add-job", "job-select"]) {
    $(id).disabled = running;
  }
}

function render() {
  renderJobs();
  renderCandidates();
  renderEvidence();
  renderQuestions();
  renderBoard();
  renderRunControls();
}

function downloadFile(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = element("a");
  link.href = url;
  link.download = filename.replace(/[<>:"/\\|?*\u0000-\u001F]/g, "-");
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportOutline(review) {
  const evidence = new Map(review.report.evidence.map((item) => [item.requirement.id, item]));
  const candidate = workspace.candidates.find((item) => item.id === review.candidateId);
  const job = workspace.jobs.find((item) => item.id === review.jobId);
  const title = candidate.name + " - " + job.name;
  const rows = review.questions.map((item, index) => {
    const requirement = evidence.get(item.requirement_id)?.requirement.text || item.requirement_id;
    return "## " + (index + 1) + ". " + item.question + "\n\n" +
      "- 岗位要求：" + requirement + "\n" +
      "- 核验疑点：" + item.doubt_id + "\n" +
      "- 核验目标：" + item.focus;
  });
  const receipt = review.report.closure_receipt;
  const metadata = receipt ? "- 报告版本：" + receipt.report_version +
    "\n- 结单凭据：" + receipt.receipt_id + "\n" : "";
  downloadFile("# 面试提纲\n\n" + title + "\n\n" + metadata + rows.join("\n\n") + "\n",
    title + " 面试提纲.md", "text/markdown;charset=utf-8");
}

function confirmOrExportOutline() {
  const review = activeReview();
  if (!review || isStale(review) || editingQuestionId !== null) return;
  if (review.receipt) {
    exportOutline(review);
    return;
  }
  confirmationTarget = { runId: review.runId, revision: review.revision };
  $("confirm-context").textContent =
    workspace.jobs.find((item) => item.id === review.jobId).name + " · " +
    workspace.candidates.find((item) => item.id === review.candidateId).name;
  $("reviewer-name").value = "";
  $("reviewer-name").setCustomValidity("");
  $("confirm-dialog").showModal();
}

async function confirmReview(event) {
  event.preventDefault();
  const review = activeReview();
  if (!review || confirmationTarget?.runId !== review.runId ||
      confirmationTarget.revision !== review.revision || isStale(review)) {
    $("confirm-dialog").close();
    notice("报告已更新，请查看最新版本后重新确认。", true);
    return;
  }
  const input = $("reviewer-name");
  const name = input.value.trim();
  if (!name) {
    input.setCustomValidity("请输入 HR 确认人。");
    input.reportValidity();
    return;
  }
  try {
    await request("/api/runs/" + review.runId + "/confirm", jsonOptions("POST", {
      revision: review.revision,
      confirmed_by: name,
      idempotency_key: "confirm:" + review.runId + ":rev-" + review.revision,
    }));
    $("confirm-dialog").close();
    selectedRunId = review.runId;
    await refreshWorkspace();
    const confirmed = activeReview();
    if (confirmed) exportOutline(confirmed);
    render();
    notice("结单凭据已写入 SQLite，可单独导出。");
  } catch (error) {
    notice(error.message, true);
  }
}

function exportReport() {
  const review = activeReview();
  if (!review) return;
  downloadFile(JSON.stringify(review.report, null, 2),
    workspace.candidates.find((item) => item.id === review.candidateId).name + " 核验证据.json",
    "application/json");
}

async function refreshWorkspace() {
  const preferences = readPreferences();
  const data = await request("/api/workspace");
  workspace = {
    ...data,
    jobs: data.jobs.map((job) => ({ ...job, requirements: job.jd.split(/\n/).filter(Boolean) })),
    candidates: data.candidates.map((candidate) => ({
      ...candidate, blocks: candidate.blocks || [], sample: Boolean(candidate.sample),
    })),
    jobId: workspace.jobs.some((item) => item.id === workspace.jobId)
      ? workspace.jobId : preferences.jobId,
    candidateId: workspace.candidates.some((item) => item.id === workspace.candidateId)
      ? workspace.candidateId : preferences.candidateId,
  };
  if (!workspace.jobs.some((item) => item.id === workspace.jobId)) workspace.jobId = workspace.jobs[0]?.id;
  if (!workspace.candidates.some((item) => item.id === workspace.candidateId)) {
    workspace.candidateId = workspace.candidates[0]?.id;
  }
  if (selectedRunId && !workspace.runs.some((run) => run.id === selectedRunId && run.report)) selectedRunId = null;
  savePreferences();
}

function upsertRun(run) {
  const index = workspace.runs.findIndex((item) => item.id === run.id);
  if (index >= 0) workspace.runs[index] = run;
  else workspace.runs.unshift(run);
}

async function pollRun(runId) {
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    const progress = await request("/api/runs/" + runId + "/progress");
    const existing = workspace.runs.find((item) => item.id === runId) || {};
    const run = { ...existing, ...progress };
    upsertRun(run);
    render();

    if (["completed", "failed", "needs_review"].includes(run.status)) {
      const finished = await request("/api/runs/" + runId);
      upsertRun(finished);
      return finished;
    }
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  throw new Error("核验仍在后台运行，可在岗位看板查看进度。");
}

async function runReview(mode) {
  if (running || !activeJob() || !activeCandidate()) return;
  running = true;
  renderRunControls();
  notice("已创建独立运行，正在通过 MCP 检索冻结材料…");
  try {
    const run = await request("/api/runs", jsonOptions("POST", {
      job_id: activeJob().id,
      candidate_id: activeCandidate().id,
      mode,
      strategy: $("strategy").value,
      retrieval: $("retrieval").value,
      idempotency_key: crypto.randomUUID(),
    }));
    selectedRunId = run.id;
    upsertRun(run);
    setView("detail");
    render();
    const finished = await pollRun(run.id);
    await refreshWorkspace();
    selectedRunId = finished.id;
    setView(finished.status === "completed" ? "detail" : "board");
    render();
    notice(finished.status === "completed" ? "核验完成，报告、引用与轨迹已保存。" :
      finished.error || "核验进入人工待办。", finished.status !== "completed");
  } catch (error) {
    notice(error.message, true);
  } finally {
    running = false;
    renderRunControls();
  }
}

async function runBatch() {
  if (running || !selectedBatchCandidates.size || !activeJob()) return;
  running = true;
  renderRunControls();
  try {
    const batch = await request("/api/batches", jsonOptions("POST", {
      job_id: activeJob().id,
      candidate_ids: [...selectedBatchCandidates],
      mode: $("mode").value,
      strategy: $("strategy").value,
      retrieval: $("retrieval").value,
      idempotency_key: crypto.randomUUID(),
    }));
    notice("批次已创建，正在并行核验 " + batch.runs.length + " 位候选人…");
    for (const run of batch.runs) upsertRun(run);
    selectedRunId = batch.runs[0]?.id || null;
    setView("board");
    render();
    const results = await Promise.all(batch.runs.map((run) => pollRun(run.id)));
    await refreshWorkspace();
    render();
    const done = results.filter((run) => run.status === "completed").length;
    notice("批次完成 " + done + "/" + results.length + " 份，失败或待复核项已进入人工待办。",
      done !== results.length);
  } catch (error) {
    await refreshWorkspace().catch(() => {});
    render();
    notice(error.message, true);
  } finally {
    running = false;
    renderRunControls();
  }
}

async function retryRun(runId) {
  try {
    const run = await request("/api/runs/" + runId + "/retry", { method: "POST" });
    selectedRunId = run.id;
    upsertRun(run);
    setView("detail");
    render();
    await pollRun(run.id);
    await refreshWorkspace();
    render();
    notice("单项重试已完成。");
  } catch (error) {
    notice(error.message, true);
  }
}

function showResume(candidate = null) {
  editingCandidateId = candidate?.id || null;
  importedBlocks = candidate?.blocks || null;
  $("resume-dialog-title").textContent = candidate ? "简历材料" : "新增候选人";
  $("candidate-name").value = candidate?.name || "";
  $("resume-input").value = candidate ? candidate.blocks.map((block) => block.text).join("\n\n") : "";
  $("resume-file").value = "";
  $("upload-status").textContent = "最大 5 MB，扫描 PDF 需先提取文字。";
  $("resume-dialog").showModal();
}

function showJob(job = null) {
  editingJobId = job?.id || null;
  $("job-dialog-title").textContent = job ? "编辑岗位要求" : "新增岗位";
  $("job-name").value = job?.name || "";
  $("job-input").value = job?.jd || "";
  $("job-dialog").showModal();
}

async function saveJob(event) {
  event.preventDefault();
  const body = { name: $("job-name").value.trim(), jd: $("job-input").value.trim() };
  if (!body.name || !body.jd) return;
  try {
    if (editingJobId) await request("/api/jobs/" + editingJobId, jsonOptions("PUT", body));
    else {
      const job = await request("/api/jobs", jsonOptions("POST", body));
      workspace.jobId = job.id;
    }
    $("job-dialog").close();
    await refreshWorkspace();
    render();
    notice("岗位版本已保存。");
  } catch (error) {
    notice(error.message, true);
  }
}

async function saveCandidate(event) {
  event.preventDefault();
  const name = $("candidate-name").value.trim();
  const text = $("resume-input").value;
  if (!name || !text.trim()) return;
  const blocks = importedBlocks || [{ text }];
  try {
    const result = editingCandidateId
      ? await request("/api/candidates/" + editingCandidateId,
        jsonOptions("PUT", { name, resume: blocks }))
      : await request("/api/candidates", jsonOptions("POST", { name, resume: blocks }));
    workspace.candidateId = result.id;
    $("resume-dialog").close();
    await refreshWorkspace();
    render();
    notice("简历材料已保存为版本 " + result.version + "。");
  } catch (error) {
    notice(error.message, true);
  }
}

async function initialize() {
  const preferences = readPreferences();
  try {
    const legacyText = localStorage.getItem(legacyStorageKey);
    if (legacyText && localStorage.getItem("zhiyin-server-imported-v1") !== "true") {
      try {
        const legacy = JSON.parse(legacyText);
        if (legacy?.jobs && legacy?.candidates) {
          await request("/api/import", jsonOptions("POST", { workspace: legacy }));
          localStorage.setItem("zhiyin-server-imported-v1", "true");
        }
      } catch (error) {
        notice("旧浏览器数据暂未迁移，原数据已保留：" + error.message, true);
      }
    }
    workspace.jobId = preferences.jobId;
    workspace.candidateId = preferences.candidateId;
    selectedRunId = preferences.selectedRunId || null;
    await refreshWorkspace();
    setView(preferences.view || "board");
    $("service-status").dataset.ready = "true";
    $("service-status").textContent = "SQLite 服务就绪";
    const health = await request("/api/health");
    $("mode").querySelector('option[value="model"]').disabled = !health.model_configured;
    const embeddingOption = $("retrieval").querySelector('option[value="embedding"]');
    const rrfOption = $("retrieval").querySelector('option[value="rrf"]');
    embeddingOption.disabled = !health.embedding_configured;
    embeddingOption.textContent = health.embedding_configured ? "Embedding" : "Embedding · 需配置";
    rrfOption.disabled = !health.embedding_configured;
    rrfOption.textContent = health.embedding_configured ? "RRF" : "RRF · 需配置";
    render();
  } catch (error) {
    $("service-status").dataset.ready = "false";
    $("service-status").textContent = "服务连接失败";
    notice(error.message + " 请确认服务已启动。", true);
  }
  renderRunControls();
}

$("job-select").addEventListener("change", () => {
  workspace.jobId = $("job-select").value;
  selectedRunId = null;
  savePreferences();
  render();
});
$("show-board").addEventListener("click", () => setView("board"));
$("show-detail").addEventListener("click", () => setView("detail"));
$("edit-jd").addEventListener("click", () => showJob(activeJob()));
$("job-form").addEventListener("submit", saveJob);
$("edit-resume").addEventListener("click", () => showResume(activeCandidate()));
$("add-candidate").addEventListener("click", () => showResume());
$("batch-import").addEventListener("click", () => $("resume-batch-input").click());
$("resume-batch-input").addEventListener("change", async () => {
  const files = [...$("resume-batch-input").files];
  $("resume-batch-input").value = "";
  if (!files.length) return;
  let imported = 0;
  const failures = [];
  for (const file of files) {
    try {
      const body = new FormData();
      body.append("file", file);
      const blocks = await request("/api/extract", { method: "POST", body });
      const name = file.name.replace(/\.[^.]*$/, "").slice(0, 80);
      await request("/api/candidates", jsonOptions("POST", { name, resume: blocks }));
      imported += 1;
    } catch (error) {
      failures.push(file.name + " · " + error.message);
    }
  }
  await refreshWorkspace();
  render();
  notice("已导入 " + imported + "/" + files.length + " 份简历。" +
    (failures.length ? " 失败项：" + failures.join("；") : ""), failures.length > 0);
});
$("add-job").addEventListener("click", () => showJob());
$("resume-form").addEventListener("submit", saveCandidate);
$("resume-run-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const runId = resumeTargetRunId;
  const context = $("resume-run-context").value.trim();
  if (!runId || !context) return;
  $("resume-run-dialog").close();
  resumeTargetRunId = null;
  resumeRun(runId, context);
});
$("resume-input").addEventListener("input", () => { importedBlocks = null; });
$("resume-file").addEventListener("change", async () => {
  const file = $("resume-file").files[0];
  $("resume-file").value = "";
  if (!file) return;
  $("upload-status").textContent = "正在提取文本…";
  try {
    const body = new FormData();
    body.append("file", file);
    importedBlocks = await request("/api/extract", { method: "POST", body });
    $("resume-input").value = importedBlocks.map((block) => block.text).join("\n\n");
    if (!$("candidate-name").value.trim()) $("candidate-name").value = file.name.replace(/\.[^.]*$/, "").slice(0, 80);
    $("upload-status").textContent = "已提取 " + file.name + "，保存前可核对原文。";
  } catch (error) {
    $("upload-status").textContent = error.message;
    $("upload-status").dataset.error = "true";
  }
});
for (const control of document.querySelectorAll("[data-close]")) {
  control.addEventListener("click", () => $(control.dataset.close).close());
}
for (const control of $("filter-bar").querySelectorAll("button")) {
  control.addEventListener("click", () => {
    selectFilter(control.dataset.filter);
    renderEvidence();
  });
}
$("run-review").addEventListener("click", () => {
  if ($("mode").value === "model") {
    $("model-dialog").returnValue = "";
    $("model-dialog").showModal();
  } else {
    runReview("demo");
  }
});
$("model-dialog").addEventListener("close", () => {
  if ($("model-dialog").returnValue === "run") runReview("model");
});
$("confirm-outline").addEventListener("click", confirmOrExportOutline);
$("confirm-form").addEventListener("submit", confirmReview);
$("reviewer-name").addEventListener("input", () => $("reviewer-name").setCustomValidity(""));
$("confirm-dialog").addEventListener("close", () => { confirmationTarget = null; });
$("export-receipt").addEventListener("click", () => {
  const receipt = activeReview()?.report.closure_receipt;
  if (receipt) downloadFile(JSON.stringify(receipt, null, 2),
    receipt.receipt_id + " 结单凭据.json", "application/json");
});
$("export-report").addEventListener("click", exportReport);
$("run-batch").addEventListener("click", runBatch);

initialize();
