// Privacy-first Google Analytics 4 consent gate for marsgrid.ibbybenali.ai
// Mirrors ibbybenali.ai (/assets/js/consent.js): Google Analytics (G-MFWLHHRQLH) is NEVER fetched,
// no cookie is set, and no request leaves the page until the visitor clicks "Accept".
// Runs only on *.ibbybenali.ai (never on localhost or *.pages.dev previews unless ?consent=preview).
(function () {
  "use strict";
  var GA_ID = "G-MFWLHHRQLH";
  var KEY = "ibbybenali-consent";
  var live = /(^|\.)ibbybenali\.ai$/.test(location.hostname);
  var preview = !live && new URLSearchParams(location.search).get("consent") === "preview";
  if (!live && !preview) return;

  var banner = document.createElement("div");
  banner.className = "consent";
  banner.hidden = true;
  banner.setAttribute("role", "dialog");
  banner.setAttribute("aria-label", "Analytics choice");
  banner.tabIndex = -1;
  banner.innerHTML =
    '<p>This site uses analytics cookies to see how visitors use it. <a href="https://ibbybenali.ai/privacy/#cookies" target="_blank" rel="noopener">Privacy</a></p>' +
    '<div class="consent__row"><button type="button" class="consent__btn" data-allow>Accept</button><button type="button" class="consent__btn" data-decline>Decline</button></div>';

  var style = document.createElement("style");
  style.textContent =
    ".consent{position:fixed;z-index:60;left:16px;right:16px;bottom:16px;max-width:520px;margin:0 auto;display:grid;gap:12px;padding:18px 20px;border:1px solid rgba(225,167,192,.26);border-radius:10px;background:#190b12;color:#f7eff3;box-shadow:0 20px 50px rgba(0,0,0,.45);font-family:inherit;text-align:left}" +
    ".consent[hidden]{display:none}" +
    ".consent p{margin:0;max-width:none;font-size:14px;line-height:1.55;color:#d6c4ce}" +
    ".consent p b{color:#f7eff3;font-weight:600}" +
    ".consent__row{display:flex;flex-wrap:wrap;gap:10px}" +
    ".consent__btn{display:inline-flex;align-items:center;min-height:44px;padding:0 18px;border:0;border-radius:999px;font:inherit;font-size:14px;font-weight:500;line-height:1.2;cursor:pointer;background:transparent;color:#f7eff3;box-shadow:inset 0 0 0 1px rgba(247,239,243,.6)}" +
    ".consent__btn:hover{background:rgba(247,239,243,.1)}" +
    ".consent p a{color:#f7eff3;text-decoration:underline;text-decoration-color:#d5f45a;text-underline-offset:3px}" +
    ".consent p a:focus-visible,.consent:focus-visible,.consent__btn:focus-visible{outline:2px solid #d5f45a;outline-offset:2px}" +
    "@media print{.consent{display:none}}";
  document.head.appendChild(style);
  document.body.append(banner);

  var stored = function () {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  };
  var store = function (v) {
    try { localStorage.setItem(KEY, v); } catch (e) {}
  };

  var loaded = false;
  var loadGA = function () {
    window["ga-disable-" + GA_ID] = false;
    if (loaded || !live) return;
    loaded = true;
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.gtag("js", new Date());
    window.gtag("config", GA_ID, {
      allow_google_signals: false,
      allow_ad_personalization_signals: false,
    });
    var s = document.createElement("script");
    s.async = true;
    s.src = "https://www.googletagmanager.com/gtag/js?id=" + encodeURIComponent(GA_ID);
    document.head.appendChild(s);
  };

  var clearGA = function () {
    if (!live) return;
    document.cookie.split(";").forEach(function (c) {
      var name = c.split("=")[0].trim();
      if (name !== "_ga" && name.indexOf("_ga_") !== 0) return;
      ["", "; domain=.ibbybenali.ai", "; domain=" + location.hostname].forEach(function (d) {
        document.cookie = name + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/" + d;
      });
    });
  };

  var decide = function (v) {
    window["ga-disable-" + GA_ID] = v !== "granted";
    if (live) store(v);
    banner.hidden = true;
    if (v === "granted") loadGA();
    else clearGA();
    if (v !== "granted" && loaded) location.reload();
  };

  banner.querySelector("[data-allow]").addEventListener("click", function () { decide("granted"); });
  banner.querySelector("[data-decline]").addEventListener("click", function () { decide("denied"); });

  var choice = preview ? null : stored();
  window["ga-disable-" + GA_ID] = choice !== "granted";
  if (choice === "granted") loadGA();
  else clearGA();
  if (choice !== "granted" && choice !== "denied") banner.hidden = false;

  document.querySelectorAll("[data-consent-open]").forEach(function (b) {
    b.hidden = false;
    b.addEventListener("click", function () {
      banner.hidden = false;
      banner.focus();
    });
  });
})();
