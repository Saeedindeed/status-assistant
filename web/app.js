// The chat page: verify (case reference + date of birth) -> keep the session token in memory -> chat.
// Every assistant reply shows which tools ran, so a demo makes the agent's steps visible.

const TEXT = {
  en: {
    title: "Applicant Status Assistant", subtitle: "Example Verify · demo with synthetic data",
    verifyIntro: "Use the sample case to try the demo.", caseRef: "Case reference", dob: "Date of birth",
    loadSample: "Use sample details", switchCase: "Clear chat and switch case",
    chatExample: "Try asking which documents are missing.",
    verifyButton: "Continue", signedIn: "Verified case", askPlaceholder: "Ask about your case…", send: "Send",
    tools: "Tools", noTools: "no tools", human: "queued for demo staff", switchTo: "العربية",
    expired: "Your session expired. Please verify again.",
    unavailable: "Could not reach the demo. Please try again.", invalidFields: "Please check the fields.",
  },
  ar: {
    title: "مساعد حالة الطلبات", subtitle: "Example Verify · عرض تجريبي ببيانات وهمية",
    verifyIntro: "استخدم الملف التجريبي لتجربة المساعد.", caseRef: "رقم الملف", dob: "تاريخ الميلاد",
    loadSample: "استخدام بيانات تجريبية", switchCase: "مسح المحادثة وتبديل الملف",
    chatExample: "جرّب السؤال عن المستندات الناقصة.",
    verifyButton: "متابعة", signedIn: "الملف المؤكَّد", askPlaceholder: "اسأل عن ملفك…", send: "إرسال",
    tools: "الأدوات", noTools: "بدون أدوات", human: "أُضيف الطلب إلى قائمة المتابعة التجريبية", switchTo: "English",
    expired: "انتهت الجلسة. يرجى التحقق مرة أخرى.",
    unavailable: "تعذّر الاتصال بالعرض التجريبي. يرجى المحاولة مجدداً.", invalidFields: "يرجى التحقق من الحقول.",
  },
};

let lang = "en";
let token = null;
let sessionVersion = 0;
const history = []; // the last turns, sent with each message so the assistant has context

const $ = (selector) => document.querySelector(selector);

function resetSession() {
  sessionVersion += 1;
  token = null;
  history.length = 0;
  $("#messages").replaceChildren();
  $("#case").textContent = "";
  $("#ask input").value = "";
  $("#ask button").disabled = false;
  $("#chat").hidden = true;
  $("#verify").hidden = false;
}

function applyLanguage() {
  const t = TEXT[lang];
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t[el.dataset.i18n]; });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t[el.dataset.i18nPlaceholder]; });
  $("#lang").textContent = t.switchTo;
}

function addMessage(role, text, reply) {
  const li = document.createElement("li");
  li.className = role;
  li.dir = "auto"; // the browser picks RTL for Arabic text and LTR for English, per message
  li.textContent = text;
  if (reply) {
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `${TEXT[lang].tools}: `;
    if (reply.tools.length === 0) meta.append(TEXT[lang].noTools);
    reply.tools.forEach((tool) => {
      const chip = document.createElement("span");
      chip.className = tool.ok ? "tool" : "tool failed";
      chip.textContent = tool.ok ? tool.name : `${tool.name} ✗`;
      meta.append(chip);
    });
    if (reply.needs_human) meta.append(` · ${TEXT[lang].human}`);
    li.append(meta);
  }
  $("#messages").append(li);
  li.scrollIntoView({ block: "end" });
}

async function postJson(url, body, headers = {}) {
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    return { ok: resp.ok, status: resp.status, data };
  } catch {
    return { ok: false, status: 0, data: { detail: TEXT[lang].unavailable } };
  }
}

$("#lang").addEventListener("click", () => {
  lang = lang === "en" ? "ar" : "en";
  applyLanguage();
});

$("#load-sample").addEventListener("click", () => {
  $("#verify input[name=case_ref]").value = "EV-0003";
  $("#verify input[name=date_of_birth]").value = "1989-10-09";
  $("#verify-error").textContent = "";
  $("#verify button[type=submit]").focus();
});

$("#switch-case").addEventListener("click", () => {
  resetSession();
  $("#verify-error").textContent = "";
  $("#load-sample").focus();
});

$("#verify").addEventListener("submit", async (event) => {
  event.preventDefault();
  resetSession();
  const version = sessionVersion;
  $("#verify-error").textContent = "";
  const form = new FormData(event.target);
  const { ok, data } = await postJson("/v1/verify", Object.fromEntries(form));
  if (version !== sessionVersion) return;
  if (!ok) {
    $("#verify-error").textContent = typeof data.detail === "string" ? data.detail : TEXT[lang].invalidFields;
    return;
  }
  token = data.token;
  $("#case").textContent = data.case_ref;
  event.target.reset();
  $("#verify").hidden = true;
  $("#chat").hidden = false;
  $("#ask input").focus();
});

$("#ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = event.target.message;
  const button = event.target.querySelector("button");
  const message = input.value.trim();
  if (!token || button.disabled || !message) return;
  const version = sessionVersion;
  input.value = "";
  addMessage("user", message);
  button.disabled = true;
  const { ok, status, data } = await postJson("/v1/chat", { message, history: history.slice(-6) },
    { Authorization: `Bearer ${token}` });
  if (version !== sessionVersion) return;
  button.disabled = false;
  if (status === 401) {
    resetSession();
    $("#verify-error").textContent = TEXT[lang].expired;
    return;
  }
  if (!ok) {
    addMessage("assistant", typeof data.detail === "string" ? data.detail : TEXT[lang].unavailable);
    return;
  }
  addMessage("assistant", data.answer, data);
  history.push({ role: "user", content: message }, { role: "assistant", content: data.answer });
});

applyLanguage();
