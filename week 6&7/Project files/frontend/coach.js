(function () {
  "use strict";

  const section = document.querySelector('[data-section="coach"]');
  if (!section) return;

  const API_BASE = window.COACH_API_URL || (
    window.location.protocol === "file:"
      ? "http://127.0.0.1:8000"
      : `${window.location.protocol}//${window.location.hostname || "localhost"}:8000`
  );
  const MAX_HISTORY = 8;
  const REQUEST_TIMEOUT_MS = 60000;
  const INTENT_LABELS = {
    cv_line_feedback: "CV line feedback",
    cv_summary: "CV summary",
    cv_review: "Whole CV review",
    interview_practice: "Interview practice",
    rubric_or_contest: "Rubric / feedback review",
    skills_or_career_advice: "Skills and career advice",
    small_talk: "Conversation",
    unclear: "Clarifying your request"
  };
  const PERSONA_LABELS = {
    mariam: { name: "Mariam", level: "Beginner" },
    daniel: { name: "Daniel", level: "Intermediate · interview practice" },
    aiko: { name: "Aiko", level: "Advanced · rubric and appeals" }
  };
  const FOCUS_LABELS = { clarity: "Clarity", relevance: "Relevance", evidence: "Evidence" };
  const LEVEL_LABELS = { strong: "Strong", developing: "Developing", needs_work: "Needs work" };

  const $ = (selector) => section.querySelector(selector);
  const log = $("#coach-log");
  const form = $("#coach-form");
  const input = $("#coach-input");
  const questionInput = $("#coach-question");
  const jobInput = $("#coach-jd");
  const plainBox = $("#coach-plain");
  const alwaysWhyBox = $("#coach-always-why");
  const sendButton = $("#coach-send");
  const statusEl = $("#coach-status");
  const countEl = $("#coach-count");
  const hintEl = $("#coach-input-hint");
  const focusFieldset = $("#coach-focus");
  const modeLine = $("#coach-mode-line");
  const modeOptions = $("#coach-mode-options");
  const changeModeButton = $("#coach-change-mode");
  const styleLabel = $("#coach-style-label");
  const confidenceLine = $("#coach-confidence");
  const signalsList = $("#coach-style-signals");
  const rubricEditor = $("#coach-rubric-editor");
  const intentLine = $("#coach-intent-line");
  const resumeSelect = $("#coach-resume-select");
  const resumeState = $("#coach-resume-state");
  const resumeSummary = $("#coach-resume-summary");
  const uploadResumeButton = $("#coach-upload-resume");
  const emptyState = $("#coach-empty-state");

  function getUserId() {
    try {
      const user = JSON.parse(localStorage.getItem("user") || "null");
      const userId = Number(user && user.id);
      return Number.isInteger(userId) && userId > 0 ? userId : null;
    } catch (_) {
      return null;
    }
  }

  function sessionStorageKey() {
    return `careerCoachSession:${getUserId() || "anonymous"}`;
  }

  function conversationKey(sessionId) {
    return `careerCoachHistory:${getUserId() || "anonymous"}:${sessionId}`;
  }

  function readConversation(sessionId) {
    try {
      const saved = JSON.parse(localStorage.getItem(conversationKey(sessionId)) || "null");
      const messages = Array.isArray(saved) ? saved : saved && saved.messages;
      return {
        messages: Array.isArray(messages)
          ? messages.filter((turn) =>
            turn && ["user", "assistant"].includes(turn.role) && typeof turn.content === "string"
          ).slice(-MAX_HISTORY)
          : [],
        currentInterviewQuestion: saved && !Array.isArray(saved)
          ? String(saved.currentInterviewQuestion || "")
          : "",
        intent: saved && !Array.isArray(saved) && INTENT_LABELS[saved.intent]
          ? saved.intent
          : "unclear"
      };
    } catch (_) {
      return { messages: [], currentInterviewQuestion: "", intent: "unclear" };
    }
  }

  function resumeChoiceKey(sessionId) {
    return `careerCoachResume:${getUserId() || "anonymous"}:${sessionId}`;
  }

  function lastResumeChoiceKey() {
    return `careerCoachLastResume:${getUserId() || "anonymous"}`;
  }

  const initialSessionId = getSessionId();
  const savedConversation = readConversation(initialSessionId);
  const state = {
    sessionId: initialSessionId,
    history: savedConversation.messages,
    userId: getUserId(),
    persona: "mariam",
    manualOverride: false,
    intent: savedConversation.intent,
    confidence: 0,
    rationale: "I am still learning what kind of help you prefer.",
    rubricWeights: { clarity: 40, relevance: 30, evidence: 30 },
    currentInterviewQuestion: savedConversation.currentInterviewQuestion,
    resumes: [],
    activeResumeId: null,
    busy: false,
    started: false,
    counter: 0
  };
  const messageData = new WeakMap();

  function getSessionId() {
    try {
      const saved = localStorage.getItem(sessionStorageKey());
      if (saved && /^[a-f0-9-]{16,64}$/i.test(saved)) return saved;
      const created = crypto.randomUUID();
      localStorage.setItem(sessionStorageKey(), created);
      return created;
    } catch (_) {
      return crypto.randomUUID();
    }
  }

  function persistConversation() {
    try {
      localStorage.setItem(conversationKey(state.sessionId), JSON.stringify({
        messages: state.history.slice(-MAX_HISTORY),
        currentInterviewQuestion: state.currentInterviewQuestion,
        intent: state.intent
      }));
    } catch (_) {
      setStatus("error", "This browser could not save chat memory. The current conversation still works.");
    }
  }

  function saveResumeChoice(resumeId) {
    const savedValue = resumeId === null ? "none" : String(resumeId);
    try {
      localStorage.setItem(resumeChoiceKey(state.sessionId), savedValue);
      localStorage.setItem(lastResumeChoiceKey(), savedValue);
    } catch (_) {
      setStatus("error", "This browser could not remember your resume choice.");
    }
  }

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === false || value === null || value === undefined) continue;
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child.nodeType ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function setStatus(kind, text) {
    const prefix = { ready: "Ready", working: "Working", done: "Done", error: "Error" }[kind];
    statusEl.dataset.state = kind;
    statusEl.textContent = `${prefix}: ${text}`;
  }

  function scrollTo(node) {
    if (node && node.scrollIntoView) node.scrollIntoView({ block: "nearest" });
  }

  function selectedFocus() {
    const checked = focusFieldset.querySelector('input[name="coach-focus"]:checked');
    return checked ? checked.value : "clarity";
  }

  function updateCount() {
    countEl.textContent = `${input.value.length} / ${input.maxLength} characters`;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 240)}px`;
  }

  function setBusy(busy) {
    state.busy = busy;
    form.querySelectorAll("input, textarea, select, button").forEach((control) => {
      control.disabled = busy;
    });
    changeModeButton.disabled = busy;
    modeOptions.querySelectorAll("button").forEach((button) => {
      button.disabled = busy;
    });
    if (resumeSelect) resumeSelect.disabled = busy;
    if (uploadResumeButton) uploadResumeButton.disabled = busy;
    section.querySelector('[data-action="clear"]').disabled = busy;
    sendButton.textContent = busy ? "Sending…" : "Send";
    log.setAttribute("aria-busy", busy ? "true" : "false");
  }

  function detailText(data, fallback) {
    const detail = data && data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) return `Please check your input. ${detail[0].msg || ""}`;
    return fallback;
  }

  async function api(path, options) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const response = await fetch(`${API_BASE}${path}`, {
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        ...(options || {})
      });
      let data = null;
      try { data = await response.json(); } catch (_) { /* non-JSON error response */ }
      if (!response.ok) {
        const error = new Error(detailText(data, "Something went wrong. Please try again."));
        error.status = response.status;
        throw error;
      }
      return data;
    } catch (error) {
      if (error.name === "AbortError") {
        throw new Error("The request took too long. Your text is still here; please try again.");
      }
      if (error instanceof TypeError) {
        throw new Error("I can't reach the server. Check that the backend is running, then try again.");
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  function updateMode(persona, confidence, rationale, manualOverride, signals) {
    state.persona = PERSONA_LABELS[persona] ? persona : "mariam";
    state.manualOverride = Boolean(manualOverride);
    state.confidence = Number(confidence) || 0;
    state.rationale = rationale || "I am still learning what kind of help you prefer.";
    rubricEditor.hidden = state.persona !== "aiko";
    section.querySelectorAll("[data-persona-suggestion]").forEach((suggestion) => {
      suggestion.hidden = suggestion.dataset.personaSuggestion !== state.persona;
    });
    plainBox.checked = state.persona === "mariam";
    styleLabel.dataset.persona = state.persona;
    const personaLabel = PERSONA_LABELS[state.persona];
    styleLabel.textContent = state.manualOverride
      ? `Manual: ${personaLabel.name}`
      : state.confidence < 0.45
        ? "Detecting your style…"
        : `Detected: ${personaLabel.name} (${personaLabel.level}) · ${Math.round(state.confidence * 100)}%`;
    styleLabel.title = state.manualOverride
      ? "You selected this coaching style."
      : `${personaLabel.name}: ${personaLabel.level}. ${state.rationale}`;
    styleLabel.setAttribute(
      "aria-label",
      state.manualOverride
        ? `Manual coaching style: ${personaLabel.name}`
        : state.confidence < 0.45
          ? "Detecting your coaching style"
          : `Detected ${personaLabel.name}, ${personaLabel.level}, ${Math.round(state.confidence * 100)} percent confidence`
    );
    changeModeButton.textContent = state.manualOverride ? "Back to automatic" : "Not me? Change mode";
    changeModeButton.setAttribute(
      "aria-label",
      state.manualOverride ? "Back to automatic persona detection" : "Not me? Change mode"
    );
    modeLine.textContent = state.manualOverride
      ? state.rationale
      : state.confidence < 0.45
        ? "I’ll keep things simple while I learn your preferred coaching style."
        : state.rationale;
    confidenceLine.textContent = manualOverride
      ? "Confidence: set by you"
      : `Confidence: ${Math.round(state.confidence * 100)}%`;
    signalsList.replaceChildren(...(Array.isArray(signals) ? signals : []).slice(0, 3).map(
      (signal) => h("li", null, signal)
    ));
    if (!signalsList.children.length && !manualOverride) {
      signalsList.append(h("li", null, "Not enough writing signals yet; using a simple default."));
    }
  }

  function updateIntent(intent) {
    state.intent = INTENT_LABELS[intent] ? intent : "unclear";
    intentLine.textContent = `Current request: ${INTENT_LABELS[state.intent]}.`;
  }

  function appendNotice(text, retry) {
    const node = h(
      "div",
      { class: "coach-notice coach-notice-error", role: "alert" },
      h("strong", null, "Error: "),
      text,
      retry ? h("button", { type: "button", class: "coach-btn", onclick: retry }, "Try again") : null
    );
    log.append(node);
    scrollTo(node);
  }

  function appendSystemMessage(text) {
    const node = h("p", { class: "coach-system-message", role: "status" }, text);
    log.append(node);
    scrollTo(node);
  }

  function appendStoredHistory() {
    if (!state.history.length || log.dataset.historyRendered === "true") return;
    emptyState.hidden = true;
    state.history.forEach((turn) => {
      if (turn.role === "user") {
        appendUser(turn.content);
      } else {
        log.append(h(
          "article",
          { class: "coach-msg coach-msg-bot", "aria-label": "Earlier AI coach reply" },
          h("p", { class: "coach-msg-who" }, h("span", { class: "coach-badge", "aria-label": "AI" }, "AI")),
          h("p", { class: "coach-msg-text", dir: "auto" }, turn.content)
        ));
      }
    });
    log.dataset.historyRendered = "true";
  }

  function appendUser(text) {
    emptyState.hidden = true;
    const node = h(
      "article",
      { class: "coach-msg coach-msg-user", "aria-label": "Your message" },
      h("p", { class: "coach-msg-who" }, h("span", { class: "coach-badge coach-badge-user", "aria-label": "You" }, "You")),
      h("p", { class: "coach-msg-text", dir: "auto" }, text)
    );
    log.append(node);
    scrollTo(node);
  }

  function appendGreeting(greeting) {
    log.append(h(
      "article",
      { class: "coach-msg coach-msg-bot", "aria-label": "Welcome from the AI coach" },
      h("p", { class: "coach-msg-who" }, h("span", { class: "coach-badge", "aria-label": "AI" }, "AI")),
      h("p", { class: "coach-msg-text" }, greeting.message)
    ));
  }

  function buildWhy(resp, id) {
    const parts = [];
    if (resp.resume_source) parts.push(
      h("section", { class: "coach-why-section" },
        h("h3", null, "Resume source"),
        h("p", null, `Based on: ${resp.resume_source}`)
      )
    );
    parts.push(h("section", { class: "coach-why-section" },
      h("h3", null, "Evidence"),
      resp.evidence && resp.evidence.length
        ? h("ul", { class: "coach-evidence" }, resp.evidence.slice(0, 3).map(
          (quote) => h("li", { dir: "auto" }, `“${quote}”`)
        ))
        : h("p", null, resp.evidence_verified === false
          ? "No supporting line could be verified."
          : "No direct quote was needed for this reply.")
    ));
    if (resp.rubric_used) {
      const criteria = Array.isArray(resp.rubric_criteria) ? resp.rubric_criteria : [];
      parts.push(h("section", { class: "coach-why-section" },
        h("h3", null, "Rubric"),
        criteria.length
          ? h("ul", { class: "coach-rubric-list" }, criteria.map((item) =>
            h("li", null,
              `${item.label}${item.weight !== null && item.weight !== undefined ? ` (${item.weight}%)` : ""}`,
              item.score ? ` — ${LEVEL_LABELS[item.score] || item.score}` : "",
              item.description ? h("span", { class: "coach-note" }, item.description) : null
            )
          ))
          : null,
        resp.practice_score !== null && resp.practice_score !== undefined
          ? h("p", null, `Weighted practice score: ${resp.practice_score}/100. Not a hiring score.`)
          : null
      ));
    }
    parts.push(
      h("section", { class: "coach-why-section" },
        h("h3", null, "Reason"),
        h("p", { dir: "auto" }, resp.reason || "This reply addresses your request.")
      ),
      h("section", { class: "coach-why-section" },
        h("h3", null, "Limits"),
        h("p", { dir: "auto" }, resp.limitations || "No additional limits were noted.")
      )
    );
    return h("div", { class: "coach-why", id, hidden: true }, parts);
  }

  function formatAnswer(text) {
    const container = h("div", { class: "coach-answer-content", dir: "auto" });
    let bullets = [];
    const flushBullets = () => {
      if (bullets.length) {
        container.append(h("ul", null, bullets.map((item) => h("li", null, item))));
        bullets = [];
      }
    };
    String(text || "").split(/\r?\n/).forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) {
        flushBullets();
      } else if (/^[-•]\s+/.test(line)) {
        bullets.push(line.replace(/^[-•]\s+/, ""));
      } else {
        flushBullets();
        const heading = line.match(/^([A-Z][\w /-]{1,28}):\s*(.*)$/);
        container.append(heading
          ? h("p", { class: "coach-answer-heading" },
            h("strong", null, `${heading[1]}:`),
            heading[2] ? ` ${heading[2]}` : ""
          )
          : h("p", null, line));
      }
    });
    flushBullets();
    return container;
  }

  function appendBot(resp, request) {
    const whyId = `coach-why-${++state.counter}`;
    const article = h(
      "article",
      { class: "coach-msg coach-msg-bot", "data-response-id": resp.response_id, "aria-label": "AI coach reply" },
      h(
        "p",
        { class: "coach-msg-who" },
        h("span", { class: "coach-badge", "aria-label": "AI" }, "AI"),
        h("span", { class: "coach-tag" }, INTENT_LABELS[resp.intent] || "Coach"),
        resp.level ? h("span", { class: "coach-tag" }, LEVEL_LABELS[resp.level]) : null,
        resp.interview_progress
          ? h("span", { class: "coach-tag" }, `${resp.interview_progress.completed} of ${resp.interview_progress.total} answers`)
          : null,
        resp.practice_score !== null && resp.practice_score !== undefined
          ? h("span", { class: "coach-tag" }, `Practice score: ${resp.practice_score}/100`)
          : null
      ),
      h("div", { class: "coach-msg-text", lang: resp.language }, formatAnswer(resp.answer)),
      resp.resume_source
        ? h("p", { class: "coach-source" }, `Based on: ${resp.resume_source}`)
        : null,
      resp.evidence && resp.evidence.length
        ? h(
          "div",
          { class: "coach-visible-evidence", dir: "auto", "aria-label": "Verified evidence" },
          h("strong", null, resp.resume_source ? "From this resume" : "From your text"),
          h("ul", null, resp.evidence.slice(0, 3).map((quote) => h("li", null, `“${quote}”`)))
        )
        : null,
      resp.issues && resp.issues.length
        ? h("div", { class: "coach-issues" },
          h("strong", null, "Specific points"),
          h("ul", null, resp.issues.map((issue) => h("li", null, issue)))
        )
        : null,
      resp.rewritten_line
        ? h(
          "div",
          { class: "coach-rewrite" },
          h("strong", null, "Copyable rewrite"),
          h("blockquote", { dir: "auto" }, resp.rewritten_line),
          h("button", { type: "button", class: "coach-chip", "data-action": "copy-rewrite" }, "Copy line")
        )
        : null,
      resp.warnings && resp.warnings.length
        ? h("p", { class: "coach-warning", role: "status" }, resp.warnings[0])
        : null,
      resp.next_action ? h("p", { class: "coach-next", dir: "auto" }, h("strong", null, "Next step"), h("span", null, resp.next_action)) : null,
      h(
        "div",
        { class: "coach-actions-row", role: "group", "aria-label": "Feedback on this reply" },
        h("button", { type: "button", class: "coach-icon-button coach-why-toggle", "data-action": "why", "aria-expanded": "false", "aria-controls": whyId }, "Why this answer?"),
        h("button", { type: "button", class: "coach-icon-button", "data-action": "up", "aria-label": "Helpful", "aria-pressed": "false" }, h("span", { "aria-hidden": "true" }, "👍")),
        h("button", { type: "button", class: "coach-icon-button", "data-action": "down", "aria-label": "Not helpful", "aria-pressed": "false" }, h("span", { "aria-hidden": "true" }, "👎")),
        resp.persona_id === "aiko" && resp.type === "feedback"
          ? h("button", { type: "button", class: "coach-icon-button coach-contest-button", "data-action": "challenge" }, "Contest this feedback")
          : null
      ),
      buildWhy(resp, whyId),
      h("div", { class: "coach-inline-slot" }),
      h("p", { class: "coach-inline-status", role: "status" })
    );
    messageData.set(article, { response: resp, request });
    log.append(article);
    if (alwaysWhyBox.checked) toggleWhy(article, true);
    scrollTo(article);
  }

  function toggleWhy(article, forceOpen) {
    const button = article.querySelector('[data-action="why"]');
    const panel = article.querySelector(".coach-why");
    const open = forceOpen === undefined ? panel.hidden : forceOpen;
    panel.hidden = !open;
    button.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function readRequest(message) {
    return {
      session_id: state.sessionId,
      user_id: getUserId(),
      resume_id: state.activeResumeId,
      message,
      job_description: jobInput.value.trim(),
      interview_question: state.currentInterviewQuestion || questionInput.value.trim(),
      focus: selectedFocus(),
      plain_language: plainBox.checked,
      language: "auto",
      history: state.history.slice(-MAX_HISTORY)
    };
  }

  async function send(request, clearInput) {
    if (state.busy) return;
    setBusy(true);
    setStatus("working", "The coach is preparing a reply. This can take a few seconds.");
    const pending = h("p", { class: "coach-pending", "aria-hidden": "true" }, "The coach is thinking…");
    log.append(pending);
    scrollTo(pending);
    try {
      const resp = await api("/coach/chat", { method: "POST", body: JSON.stringify(request) });
      pending.remove();
      state.sessionId = resp.session_id || state.sessionId;
      state.history = request.history.concat(
        { role: "user", content: request.message.slice(0, 2000) },
        { role: "assistant", content: resp.answer.slice(0, 2000) }
      ).slice(-MAX_HISTORY);
      updateMode(
        resp.persona_id,
        resp.persona_confidence,
        resp.persona_rationale,
        resp.manual_override,
        resp.persona_signals
      );
      updateIntent(resp.intent);
      if (resp.rubric_weights) {
        state.rubricWeights = resp.rubric_weights;
        Object.entries(resp.rubric_weights).forEach(([key, value]) => {
          const field = section.querySelector(`[data-rubric-weight="${key}"]`);
          if (field) field.value = value;
        });
      }
      if (resp.interview_progress) {
        state.currentInterviewQuestion = resp.interview_progress.next_question || "";
        questionInput.value = state.currentInterviewQuestion;
      }
      persistConversation();
      appendBot(resp, request);
      if (clearInput && input.value.trim() === request.message) {
        input.value = "";
        updateCount();
      }
      setStatus("done", "Reply ready. You can ask why, or rate this answer.");
    } catch (error) {
      pending.remove();
      if (error.status === 404 && request.resume_id !== null) {
        state.activeResumeId = null;
        saveResumeChoice(null);
        await loadResumes(true);
      }
      appendNotice(error.message, () => send(request, clearInput));
      setStatus("error", error.message);
    } finally {
      setBusy(false);
    }
  }

  function setInlineStatus(article, text) {
    article.querySelector(".coach-inline-status").textContent = text;
  }

  function markRated(article, rating) {
    article.querySelectorAll('[data-action="up"], [data-action="down"]').forEach((button) => {
      button.disabled = true;
      button.setAttribute("aria-pressed", button.dataset.action === rating ? "true" : "false");
    });
  }

  function openFeedbackForm(article, kind, trigger) {
    const slot = article.querySelector(".coach-inline-slot");
    slot.replaceChildren();
    const { response } = messageData.get(article);
    const challenge = kind === "challenge";
    const id = `coach-feedback-${++state.counter}`;
    const reason = h("textarea", { id: `${id}-reason`, rows: "3", maxlength: challenge ? "800" : "500" });
    const category = challenge ? h(
      "select",
      { id: `${id}-category` },
      h("option", { value: "unsupported" }, "It is not supported by my text"),
      h("option", { value: "incorrect" }, "It is incorrect"),
      h("option", { value: "unfair" }, "It seems unfair or biased"),
      h("option", { value: "other" }, "Something else")
    ) : null;
    const formNode = h(
      "form",
      { class: "coach-inline-form" },
      h("p", { class: "coach-note" }, "Do not include personal details. Your CV text is not saved with this feedback."),
      challenge ? h("label", { for: `${id}-category` }, "What is the problem?") : null,
      category,
      h("label", { for: `${id}-reason` }, challenge ? "Tell us what looks wrong (required)" : "What was not helpful? (optional)"),
      reason,
      h(
        "div",
        { class: "coach-inline-actions" },
        h("button", { type: "submit", class: "coach-btn" }, challenge ? "Send contest" : "Send rating"),
        h("button", { type: "button", class: "coach-btn coach-btn-quiet", "data-action": "cancel" }, "Cancel")
      )
    );
    formNode.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        slot.replaceChildren();
        trigger.focus();
      }
    });
    formNode.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = reason.value.trim();
      if (challenge && text.length < 5) {
        setInlineStatus(article, "Please explain what looks wrong in at least a few words.");
        reason.focus();
        return;
      }
      const submit = formNode.querySelector('[type="submit"]');
      submit.disabled = true;
      setInlineStatus(article, "Sending your feedback…");
      try {
        const path = challenge ? "/coach/challenge" : "/coach/feedback";
        const payload = challenge
          ? { response_id: response.response_id, category: category.value, reason: text, focus: response.focus }
          : { response_id: response.response_id, rating: "down", reason: text, focus: response.focus };
        await api(path, { method: "POST", body: JSON.stringify(payload) });
        if (!challenge) markRated(article, "down");
        setInlineStatus(article, challenge ? "Your contest was recorded for review." : "Thanks. Your rating was saved anonymously.");
        slot.replaceChildren();
        article.querySelector('[data-action="challenge"], [data-action="down"]')?.focus();
        if (challenge) {
          appendSystemMessage("Your contest was recorded. I am re-evaluating the feedback now.");
          const message = `Please re-evaluate your previous feedback. My challenge: ${text}`;
          const request = readRequest(message);
          appendUser(message);
          send(request, false);
        }
      } catch (error) {
        submit.disabled = false;
        setInlineStatus(article, `Error: ${error.message}`);
      }
    });
    slot.append(formNode);
    (category || reason).focus();
  }

  async function rateUp(article) {
    const { response } = messageData.get(article);
    try {
      await api("/coach/feedback", {
        method: "POST",
        body: JSON.stringify({ response_id: response.response_id, rating: "up", focus: response.focus })
      });
      markRated(article, "up");
      setInlineStatus(article, "Thanks. Your rating was saved anonymously.");
    } catch (error) {
      setInlineStatus(article, `Error: ${error.message}`);
    }
  }

  async function chooseMode(persona) {
    if (state.busy) return;
    setBusy(true);
    try {
      const result = await api("/coach/mode", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, persona_id: persona })
      });
      updateMode(result.persona_id, result.confidence, result.rationale, result.manual_override, result.persona_signals);
      state.rubricWeights = result.rubric_weights || state.rubricWeights;
      state.currentInterviewQuestion = "";
      questionInput.value = "";
      modeOptions.hidden = true;
      changeModeButton.setAttribute("aria-expanded", "false");
      setStatus("done", result.manual_override
        ? `Manual coaching style set to ${PERSONA_LABELS[persona].name}.`
        : "Automatic style detection is active again.");
    } catch (error) {
      setStatus("error", error.message);
    } finally {
      setBusy(false);
    }
  }

  async function saveRubric() {
    if (state.busy) return;
    const weights = {};
    section.querySelectorAll("[data-rubric-weight]").forEach((field) => {
      weights[field.dataset.rubricWeight] = Number(field.value);
    });
    if (Object.values(weights).some((value) => !Number.isInteger(value) || value < 0 || value > 100) ||
        Object.values(weights).reduce((sum, value) => sum + value, 0) !== 100) {
      setStatus("error", "Rubric weights must be whole numbers from 0 to 100 and add up to 100.");
      return;
    }
    setBusy(true);
    try {
      const result = await api("/coach/rubric", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId, weights })
      });
      state.rubricWeights = result.rubric_weights;
      setStatus("done", result.message);
    } catch (error) {
      setStatus("error", error.message);
    } finally {
      setBusy(false);
    }
  }

  function resumeDate(resume) {
    if (!resume.created_at) return "date unavailable";
    const raw = String(resume.created_at);
    const parsed = new Date(raw.includes("T") ? raw : `${raw.replace(" ", "T")}Z`);
    return Number.isNaN(parsed.getTime())
      ? raw.slice(0, 10)
      : new Intl.DateTimeFormat(undefined, { year: "numeric", month: "numeric", day: "numeric" }).format(parsed);
  }

  function resumeFilename(resume) {
    return resume.file_name || resume.filename || `Resume ${resume.id}`;
  }

  function updateResumeDisplay() {
    const selected = state.resumes.find((resume) => String(resume.id) === String(state.activeResumeId));
    if (selected) {
      resumeState.textContent = `Using: ${resumeFilename(selected)} (uploaded ${resumeDate(selected)})`;
      resumeSummary.textContent = String(selected.summary || "").replace(/\s+/g, " ").slice(0, 180);
      resumeSelect.value = String(selected.id);
    } else {
      resumeState.textContent = state.resumes.length
        ? "No active resume. Choose one above or paste redacted text."
        : "No resumes yet. Upload one or paste redacted CV text.";
      resumeSummary.textContent = "";
      resumeSelect.value = "none";
    }
  }

  async function loadResumes(resetStaleSelection) {
    const userId = getUserId();
    if (!userId) {
      state.resumes = [];
      resumeSelect.replaceChildren(h("option", { value: "none" }, "None / paste text instead"));
      resumeSelect.disabled = true;
      resumeState.textContent = "Sign in to load your resumes.";
      resumeSummary.textContent = "";
      return;
    }
    try {
      const data = await api(`/resumes?user_id=${encodeURIComponent(userId)}`, { method: "GET" });
      state.resumes = Array.isArray(data.resumes) ? data.resumes : [];
      const options = [h("option", { value: "none" }, "None / paste text instead")];
      state.resumes.forEach((resume) => {
        const summary = String(resume.summary || "").replace(/\s+/g, " ").slice(0, 80);
        const description = summary ? ` — ${summary}` : "";
        options.push(h(
          "option",
          { value: String(resume.id) },
          `${resumeFilename(resume)} · ${resumeDate(resume)}${description}`
        ));
      });
      resumeSelect.replaceChildren(...options);

      const sessionChoice = localStorage.getItem(resumeChoiceKey(state.sessionId));
      const lastChoice = localStorage.getItem(lastResumeChoiceKey());
      let choice = sessionChoice !== null ? sessionChoice : lastChoice;
      if (resetStaleSelection) {
        choice = "none";
      } else if (choice && choice !== "none" &&
          !state.resumes.some((resume) => String(resume.id) === choice)) {
        choice = null;
      }
      if (choice === null || choice === undefined) {
        choice = state.resumes.length ? String(state.resumes[0].id) : "none";
      }
      state.activeResumeId = choice === "none" ? null : choice;
      updateResumeDisplay();
      if (state.activeResumeId !== null) saveResumeChoice(state.activeResumeId);
      else if (resetStaleSelection) saveResumeChoice(null);
    } catch (error) {
      resumeState.textContent = "Could not load your resumes.";
      resumeSummary.textContent = "";
      appendNotice(error.message, () => loadResumes(false));
    }
  }

  function changeActiveResume(value, announce) {
    const nextId = value === "none" ? null : value;
    const previousId = state.activeResumeId;
    state.activeResumeId = nextId;
    saveResumeChoice(nextId);
    updateResumeDisplay();
    if (!announce || String(previousId) === String(nextId)) return;

    const selected = state.resumes.find((resume) => String(resume.id) === String(nextId));
    const notice = selected
      ? `Now using: ${resumeFilename(selected)}`
      : "Now using no saved resume. Paste redacted CV text instead.";
    appendSystemMessage(notice);
    state.history = state.history.concat({ role: "assistant", content: notice }).slice(-MAX_HISTORY);
    persistConversation();
  }

  async function copyRewrite(article) {
    const { response } = messageData.get(article);
    try {
      await navigator.clipboard.writeText(response.rewritten_line);
      setInlineStatus(article, "Rewritten line copied.");
    } catch (_) {
      setInlineStatus(article, "Copy is unavailable here. Select the rewritten line to copy it.");
    }
  }

  async function loadCoach() {
    try {
      const currentUserId = getUserId();
      if (state.userId !== currentUserId) {
        state.userId = currentUserId;
        state.sessionId = getSessionId();
        const conversation = readConversation(state.sessionId);
        log.replaceChildren();
        delete log.dataset.historyRendered;
        state.history = conversation.messages;
        state.currentInterviewQuestion = conversation.currentInterviewQuestion;
        state.intent = conversation.intent;
        state.resumes = [];
        state.activeResumeId = null;
      }
      const [greeting, saved] = await Promise.all([
        api("/coach/greeting?language=en", { method: "GET" }),
        api(`/coach/session/${encodeURIComponent(state.sessionId)}`, { method: "GET" })
      ]);
      if (!log.querySelector('[aria-label="Welcome from the AI coach"]')) appendGreeting(greeting);
      appendStoredHistory();
      updateMode(saved.persona_id, saved.confidence, saved.rationale, saved.manual_override, saved.persona_signals);
      updateIntent(state.intent);
      state.rubricWeights = saved.rubric_weights || state.rubricWeights;
      Object.entries(state.rubricWeights).forEach(([key, value]) => {
        const field = section.querySelector(`[data-rubric-weight="${key}"]`);
        if (field) field.value = value;
      });
      if (saved.interview_started) {
        questionInput.value = state.currentInterviewQuestion;
      }
      await loadResumes(false);
      setStatus("ready", "Tell me what you would like help with.");
    } catch (error) {
      appendNotice(error.message, loadCoach);
      setStatus("error", error.message);
    }
  }

  input.addEventListener("input", updateCount);
  updateCount();
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  resumeSelect.addEventListener("change", () => changeActiveResume(resumeSelect.value, true));
  uploadResumeButton.addEventListener("click", () => {
    const fileInput = document.querySelector("#resume-input");
    if (fileInput) fileInput.click();
  });
  window.addEventListener("resume-uploaded", async (event) => {
    await loadResumes(false);
    const uploadedId = String(event.detail && event.detail.resumeId);
    if (state.resumes.some((resume) => String(resume.id) === uploadedId)) {
      changeActiveResume(uploadedId, true);
    }
  });
  function chooseSuggestion(event) {
    const suggestion = event.target.closest("[data-suggestion]");
    if (!suggestion) return;
    input.value = suggestion.dataset.suggestion;
    input.removeAttribute("aria-invalid");
    updateCount();
    input.focus();
  }
  section.querySelector("#coach-suggestions").addEventListener("click", chooseSuggestion);
  section.querySelector("#coach-empty-suggestions").addEventListener("click", chooseSuggestion);

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) return;
    const message = input.value.trim();
    if (!message) {
      input.setAttribute("aria-invalid", "true");
      setStatus("error", "Please type a message first.");
      input.focus();
      return;
    }
    input.removeAttribute("aria-invalid");
    const request = readRequest(message);
    appendUser(message);
    send(request, true);
  });

  changeModeButton.addEventListener("click", () => {
    if (state.manualOverride) {
      chooseMode("auto");
      return;
    }
    modeOptions.hidden = !modeOptions.hidden;
    changeModeButton.setAttribute("aria-expanded", modeOptions.hidden ? "false" : "true");
    if (!modeOptions.hidden) modeOptions.querySelector("button").focus();
  });

  modeOptions.addEventListener("click", (event) => {
    const button = event.target.closest("[data-persona]");
    if (button) chooseMode(button.dataset.persona);
  });

  section.addEventListener("click", (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const article = button.closest(".coach-msg-bot");
    const action = button.dataset.action;
    if (action === "why") toggleWhy(article);
    else if (action === "up") rateUp(article);
    else if (action === "down" || action === "challenge") openFeedbackForm(article, action, button);
    else if (action === "copy-rewrite") copyRewrite(article);
    else if (action === "cancel") {
      article.querySelector(".coach-inline-slot").replaceChildren();
      article.querySelector('[data-action="challenge"], [data-action="down"]')?.focus();
    } else if (action === "save-rubric") saveRubric();
    else if (action === "clear") {
      const previousSession = state.sessionId;
      log.replaceChildren(emptyState);
      emptyState.hidden = false;
      delete log.dataset.historyRendered;
      state.history = [];
      state.currentInterviewQuestion = "";
      questionInput.value = "";
      state.sessionId = crypto.randomUUID();
      try {
        localStorage.removeItem(conversationKey(previousSession));
        localStorage.setItem(sessionStorageKey(), state.sessionId);
      } catch (_) { /* storage may be unavailable */ }
      saveResumeChoice(state.activeResumeId);
      state.manualOverride = false;
      updateMode("mariam", 0, "I am starting fresh and will adapt as you chat.", false, []);
      updateIntent("unclear");
      appendGreeting({ message: "Conversation cleared. Tell me what you would like help with.", privacy_note: "" });
      setStatus("ready", "Conversation cleared.");
    }
  });

  const title = $("#coach-title");
  new MutationObserver(() => {
    if (section.classList.contains("active-view")) {
      if (state.userId !== getUserId()) state.started = false;
      if (!state.started) {
        state.started = true;
        loadCoach();
      }
      if (title) title.focus({ preventScroll: true });
    }
  }).observe(section, { attributes: true, attributeFilter: ["class"] });
  if (section.classList.contains("active-view")) {
    state.started = true;
    loadCoach();
  }
  updateIntent(state.intent);
  updateCount();
})();
