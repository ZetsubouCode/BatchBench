(() => {
  "use strict";
  const root = document.getElementById("bb-kb");
  if (!root) return;
  const $ = (selector, parent = root) => parent.querySelector(selector);
  const $$ = (selector, parent = root) => Array.from(parent.querySelectorAll(selector));
  const home = $("#kb-home"), reader = $("#kb-reader"), body = $("#kb-reader-body");
  const homeSearch = $("#kb-home-search"), readerSearch = $("#kb-reader-search");
  const results = $("#kb-results"), resultList = $("#kb-result-list");
  const homeContent = $("#kb-home-content"), status = $("#kb-status");
  const articles = new Map($$(".kb-article").map(el => [el.dataset.kbId, {
    id: el.dataset.kbId, title: el.dataset.kbTitle, category: el.dataset.kbCategoryName,
    purpose: el.dataset.kbPurpose, target: el.dataset.kbTarget, aliases: el.dataset.kbAliases,
    text: el.textContent.replace(/\s+/g, " ").trim(), el
  }]));
  let current = null, section = "overview";
  let navHidden = window.matchMedia("(max-width:760px)").matches;
  const readLocal = key => { try { const value = JSON.parse(localStorage.getItem(key) || "[]"); return Array.isArray(value) ? value.filter(id => articles.has(id)) : []; } catch (_) { return []; } };
  const writeLocal = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {} };
  let saved = readLocal("bb-kb-saved"), recent = readLocal("bb-kb-recent");
  const announce = value => { status.textContent = value; };
  const make = (tag, className, value) => {
    const el = document.createElement(tag); if (className) el.className = className;
    if (value !== undefined) el.textContent = value;
    return el;
  };
  const icon = name => { const el = make("i", "bi bi-" + name); el.setAttribute("aria-hidden","true"); return el; };
  const guideTrigger = document.getElementById("bb-tool-guide");
  const isGuide = () => guideTrigger?.classList.contains("active");
  function updateURL(article, tabSection) {
    if (!isGuide()) return;
    const url = new URL(location.href);
    url.searchParams.set("tab", "guide");
    url.searchParams.delete("heading");
    if (article) { url.searchParams.set("article", article); if (tabSection !== "overview") url.searchParams.set("section", tabSection); else url.searchParams.delete("section"); }
    else { url.searchParams.delete("article"); url.searchParams.delete("section"); }
    history.replaceState(history.state, "", url);
  }
  function setNav() {
    reader.classList.toggle("kb-nav-hidden", navHidden);
    $$("[data-kb-toggle-nav]").forEach(btn => btn.setAttribute("aria-expanded", String(!navHidden)));
  }
  function updateBookmarks() {
    $$("[data-kb-bookmark]").forEach(btn => {
      const on = saved.includes(btn.dataset.kbBookmark);
      btn.setAttribute("aria-pressed", String(on));
      btn.setAttribute("aria-label", on ? "Remove bookmark" : "Save article");
      btn.title = on ? "Remove bookmark" : "Save article";
      btn.firstElementChild.className = "bi bi-bookmark" + (on ? "-fill" : "");
    });
  }
  function updateRecent() {
    $$("[data-kb-recent]").forEach(list => {
      list.replaceChildren();
      recent.slice(0, 5).forEach(id => {
        const btn = make("button"); btn.type = "button"; btn.dataset.kbOpen = id;
        if (list.closest(".kb-home")) { btn.append(icon("clock-history"), make("span", "", articles.get(id).title), icon("chevron-right")); }
        else btn.textContent = articles.get(id).title;
        list.append(btn);
      });
    });
    $("#kb-home-recent").hidden = !recent.length;
  }
  function showHome() {
    current = null; home.hidden = false; reader.hidden = true; results.hidden = true; homeContent.hidden = false;
    homeSearch.value = ""; readerSearch.value = ""; updateURL(null); updateRecent();
  }
  function showResults(title, matches, query = "", goal = false) {
    home.hidden = false; reader.hidden = true; homeContent.hidden = true; results.hidden = false; current = null;
    $("#kb-results-title").textContent = title;
    $("#kb-result-count").textContent = matches.length + (matches.length === 1 ? " article" : " articles");
    resultList.replaceChildren();
    for (const a of matches) {
      const btn = make("button", "kb-result"); btn.type = "button"; btn.dataset.kbOpen = a.id;
      const content = make("span");
      content.append(make("small","kb-result-category",a.category),make("strong","",a.title),make("small","",a.purpose));
      if (query) {
        const token = query.toLowerCase().split(/\s+/)[0]; const at = a.text.toLowerCase().indexOf(token);
        if (at >= 0) content.append(make("small","kb-result-snippet",(at > 45 ? "… " : "") + a.text.slice(Math.max(0,at-45),at+115) + "…"));
      }
      if (goal && a.target) {
        const inputOutput = $(".kb-example", a.el);
        if (inputOutput) content.append(make("small","kb-result-snippet", inputOutput.getAttribute("aria-label") ? "See visual input/output in the guide." : inputOutput.textContent.replace(/\s+/g," ").trim()));
      }
      btn.append(icon(a.target ? "book" : "journal-text"),content,icon("chevron-right"));
      if (goal && a.target) {
        const row = make("div","kb-result-row"), action = make("button","btn btn-outline-light kb-result-open","Open tool");
        action.type="button"; action.dataset.kbTool=a.target; action.setAttribute("aria-label","Open "+a.title); action.append(icon("box-arrow-up-right")); row.append(btn,action); resultList.append(row);
      } else resultList.append(btn);
    }
    if (!matches.length) {
      const empty = make("div","kb-empty"); const isSaved=title==="Saved articles"; empty.append(icon(isSaved?"bookmark":"search"),make("strong","",isSaved?"No saved articles yet":"No matching articles"),make("p","",isSaved?"Use the bookmark icon in an article to save it here.":"Try a tool name, caption, folder or image.")); resultList.append(empty);
    }
    updateURL(null);
  }
  function search(query) {
    const q = query.trim().toLowerCase();
    if (!q) { showHome(); return; }
    const terms = q.split(/\s+/).filter(Boolean);
    const scored = Array.from(articles.values()).map(a => {
      const title = a.title.toLowerCase(), alias = a.aliases.toLowerCase(), purpose = a.purpose.toLowerCase(), content = a.text.toLowerCase();
      const all = title + " " + alias + " " + purpose + " " + content;
      const score = terms.every(t=>all.includes(t)) ? terms.reduce((sum,t)=>sum+(title.includes(t)?10:0)+(alias.includes(t)?5:0)+(purpose.includes(t)?3:0)+(content.includes(t)?1:0),0) : 0;
      return {a,score};
    }).filter(x=>x.score).sort((a,b)=>b.score-a.score || a.a.title.localeCompare(b.a.title));
    showResults("Search results", scored.map(x=>x.a), q);
  }
  function updateTOC() {
    const toc = $("#kb-toc-links"); toc.replaceChildren();
    if (!current) return;
    const active = current.el;
    const headings = $$("[data-kb-heading]",active).filter(el => !el.closest("[hidden]"));
    headings.forEach((el,i) => {
      const title = $("h2",el)?.textContent || "";
      if (!title) return;
      el.id = "kb-heading-" + current.id + "-" + section + "-" + i;
      const btn = make("button","",title); btn.type = "button";
      btn.addEventListener("click",()=>{ el.scrollIntoView({block:"start",behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth"}); $("button",toc).forEach(b=>b.removeAttribute("aria-current")); btn.setAttribute("aria-current","true"); const url=new URL(location.href); url.searchParams.set("heading",el.id); history.replaceState(history.state,"",url); });
      if (!toc.childElementCount) btn.setAttribute("aria-current","true");
      toc.append(btn);
    });
  }
  function showSection(value, focus = false) {
    if (!current) return;
    const el = current.el;
    const panels = $$("[data-kb-section-panel]",el);
    section = panels.some(p=>p.dataset.kbSectionPanel===value) ? value : "overview";
    panels.forEach(p => { p.hidden = p.dataset.kbSectionPanel !== section; });
    $$(".kb-section-nav button",el).forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.kbSection===section)));
    updateTOC(); updateURL(current.id,section);
    if (focus) {
      const heading = $("[data-kb-section-panel]:not([hidden]) h2",el);
      if (heading) { heading.tabIndex=-1; heading.focus({preventScroll:true}); heading.scrollIntoView({block:"start"}); }
    }
  }
  function openArticle(id, wantedSection = "overview", focus = true) {
    const a = articles.get(id); if (!a) return false;
    current = a; home.hidden = true; reader.hidden = false; resetTreeFilter();
    for (const value of articles.values()) value.el.hidden = value.id !== id;
    $$(".kb-tree-link").forEach(btn => {
      if (btn.dataset.kbOpen === id) {
        btn.setAttribute("aria-current","page");
        for (let parent=btn.parentElement;parent&&parent!==reader;parent=parent.parentElement) if(parent.tagName==="DETAILS") parent.open=true;
      } else btn.removeAttribute("aria-current");
    });
    if (window.matchMedia("(max-width:760px)").matches) navHidden = true;
    setNav(); recent = [id,...recent.filter(x=>x!==id)].slice(0,8); writeLocal("bb-kb-recent",recent);
    updateRecent(); updateBookmarks(); showSection(wantedSection);
    if (focus) { const heading = $("h1",a.el); heading?.focus({preventScroll:true}); root.scrollIntoView({block:"start"}); }
    announce("Opened " + a.title); return true;
  }
  function openTool(target) {
    const btn = document.getElementById("bb-tool-" + target);
    if (btn) { btn.click(); return true; }
    announce("Tool is not available in this build."); return false;
  }
  root.addEventListener("click", ev => {
    const btn = ev.target.closest("button"); if (!btn) return;
    if (btn.dataset.kbOpen) { openArticle(btn.dataset.kbOpen); return; }
    if (btn.dataset.kbCategory) { showResults(btn.dataset.kbCategory,Array.from(articles.values()).filter(a=>a.category===btn.dataset.kbCategory)); homeSearch.value=""; $("#kb-results-title").focus(); return; }
    if (btn.dataset.kbGoal) { showResults(btn.dataset.kbGoalTitle,btn.dataset.kbGoal.split(",").map(id=>articles.get(id)).filter(Boolean),"",true); homeSearch.value=""; $("#kb-results-title").focus(); return; }
    if (btn.dataset.kbView === "home") { showHome(); homeSearch.focus(); return; }
    if (btn.dataset.kbView === "saved") { showResults("Saved articles",saved.map(id=>articles.get(id)).filter(Boolean)); homeSearch.value=""; $("#kb-results-title").focus(); return; }
    if (btn.dataset.kbBookmark) {
      const id = btn.dataset.kbBookmark; const wasSaved = saved.includes(id);
      saved = wasSaved ? saved.filter(x=>x!==id) : [id,...saved]; writeLocal("bb-kb-saved",saved);
      updateBookmarks(); announce(wasSaved?"Bookmark removed":"Article saved"); return;
    }
    if (btn.dataset.kbSection) { showSection(btn.dataset.kbSection,true); return; }
    if (btn.dataset.kbTool) { openTool(btn.dataset.kbTool); return; }
    if (btn.hasAttribute("data-kb-toggle-nav")) { navHidden = !navHidden; setNav(); }
  });
  homeSearch.addEventListener("input",()=>search(homeSearch.value));
  readerSearch.addEventListener("keydown",ev=>{if(ev.key==="Enter"){ev.preventDefault();homeSearch.value=readerSearch.value;search(homeSearch.value);homeSearch.focus();}});
  readerSearch.addEventListener("input",()=>{
    const q=readerSearch.value.trim().toLowerCase();
    $$(".kb-tree-link").forEach(btn=>{const a=articles.get(btn.dataset.kbOpen); btn.hidden=!!q&&!((a.title+" "+a.aliases+" "+a.purpose).toLowerCase().includes(q)); if(q&&!btn.hidden){for(let p=btn.parentElement;p&&p!==reader;p=p.parentElement)if(p.tagName==="DETAILS")p.open=true;}});
  });
  function resetTreeFilter(){readerSearch.value="";$$(".kb-tree-link").forEach(b=>b.hidden=false);}
  const help = document.getElementById("kb-context-help");
  // A non-modal tool help panel must not inherit the hidden Guide tab.
  document.body.append(help);
  const helpClose = document.getElementById("kb-help-close");
  const helpFull = document.getElementById("kb-help-full");
  let helpArticle = null;
  const helpButton = make("button","kb-context-button"); helpButton.type="button"; helpButton.id="kb-context-button"; helpButton.title="Help for this tool"; helpButton.setAttribute("aria-label","Help for this tool"); helpButton.setAttribute("aria-controls","kb-context-help"); helpButton.setAttribute("aria-expanded","false"); helpButton.hidden=true;
  helpButton.append(icon("question-circle"),make("span","","Help"));
  document.querySelector(".bb-context-bar")?.append(helpButton);
  function closeHelp(focus=false){help.hidden=true;helpButton.setAttribute("aria-expanded","false");if(focus&&!helpButton.hidden)helpButton.focus();}
  function syncHelp() {
    const key = document.querySelector(".bb-tool-menu .bb-menu-link.active")?.id.replace(/^bb-tool-/,"");
    helpArticle = Array.from(articles.values()).find(a=>a.target===key) || null;
    helpButton.hidden = !helpArticle;
    closeHelp();
    if (!isGuide()) { const url=new URL(location.href);if(url.searchParams.has("article")||url.searchParams.has("section")){url.searchParams.delete("article");url.searchParams.delete("section");url.searchParams.delete("heading");history.replaceState(history.state,"",url);} }
  }
  helpButton.addEventListener("click",()=>{
    if(!help.hidden){closeHelp(true);return;} if(!helpArticle)return;
    document.getElementById("kb-help-title").textContent=helpArticle.title;
    document.getElementById("kb-help-purpose").textContent=helpArticle.purpose;
    const content=document.getElementById("kb-help-content");content.replaceChildren();
    const use=$(".kb-use-case",helpArticle.el), steps=$("[data-kb-section-panel=overview] .kb-steps",helpArticle.el), warning=$("[data-kb-section-panel=overview] .kb-warning",helpArticle.el);
    if(use){content.append(make("h3","","When to use it"),use.cloneNode(true));}
    if(steps){content.append(make("h3","","Quick start"),steps.cloneNode(true));}
    if(warning){content.append(make("h3","","Before you begin"),warning.cloneNode(true));}
    help.hidden=false;helpButton.setAttribute("aria-expanded","true");helpClose.focus();
  });
  helpClose.addEventListener("click",()=>closeHelp(true));
  helpFull.addEventListener("click",()=>{
    const id=helpArticle?.id;if(!id)return;closeHelp();guideTrigger?.click();resetTreeFilter();openArticle(id);
  });
  document.addEventListener("keydown",ev=>{
    if(ev.key==="Escape"&&!help.hidden){ev.preventDefault();closeHelp(true);return;}
    if(ev.key==="/"&&isGuide()&&!document.querySelector(".modal.show")&&!ev.ctrlKey&&!ev.metaKey&&!ev.altKey&&!ev.target.closest("input,textarea,select,[contenteditable=true]")){ev.preventDefault();if(current){navHidden=false;setNav();readerSearch.focus();}else homeSearch.focus();}
  });
  document.querySelector(".bb-tool-menu")?.addEventListener("shown.bs.tab",()=>{
    syncHelp();if(isGuide()){resetTreeFilter();if(current)updateURL(current.id,section);}
  });
  updateRecent();updateBookmarks();setNav();
  const initial=new URLSearchParams(location.search);
  if(initial.get("tab")==="guide"&&initial.get("article")) {
    openArticle(initial.get("article"),initial.get("section")||"overview",false);
    const heading=document.getElementById(initial.get("heading")||"");
    if(heading && current?.el.contains(heading)) requestAnimationFrame(()=>heading.scrollIntoView({block:"start"}));
  }
  syncHelp();
})();
