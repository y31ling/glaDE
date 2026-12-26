"use strict";
// ===================== GLADE WebUI front-end =====================
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

// -------------------------------------------------------------------------
(function () {
  const SEEN_KEY = "glade_af_seen";           // flag: starts false (absent)
  let flag = localStorage.getItem(SEEN_KEY) === "1";
  const now = new Date();
  if (flag || now.getMonth() !== 3 || now.getDate() !== 1) return;

  const B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
  let addr = "1";
  for (let i = 0; i < 33; i++) addr += B58[Math.floor(Math.random() * B58.length)];

  const ov = document.createElement("div");
  ov.style.cssText =
    "position:fixed;inset:0;z-index:2147483647;background:#ff0000;color:#000;" +
    "display:flex;flex-direction:column;align-items:center;justify-content:center;" +
    "text-align:center;padding:6vw;gap:3vh;font-family:'Segoe UI',system-ui,sans-serif;" +
    "font-weight:800;cursor:none;user-select:none";
  ov.innerHTML =
    '<div style="font-size:clamp(24px,7vw,84px);line-height:1.1">Your PC has been hacked</div>' +
    '<div style="font-size:clamp(16px,3vw,32px);font-weight:700;max-width:26ch">' +
    "Transfer 1 BTC to the below address to unlock." +
    '</div><div style="font-size:clamp(13px,2.4vw,26px);font-family:Consolas,monospace;' +
    'word-break:break-all;background:#000;color:#ff0000;padding:.5em .8em;border-radius:6px">' +
    addr + "</div>" +
    '<div style="font-size:clamp(10px,1.4vw,14px);font-weight:400;opacity:.55;margin-top:2vh">' +
    "press any key to continue</div>";

  const show = () => {
    document.body.appendChild(ov);
    try {                                     // best-effort real fullscreen
      const r = document.documentElement.requestFullscreen();
      if (r && r.catch) r.catch(() => {});
    } catch (e) { /* no gesture: the overlay already fills the window */ }
  };

  const dismiss = () => {
    window.removeEventListener("keydown", dismiss, true);
    ov.remove();
    if (document.fullscreenElement && document.exitFullscreen)
      document.exitFullscreen().catch(() => {});
    localStorage.setItem(SEEN_KEY, "1");      // flag -> true: never again
    flag = true;
  };

  window.addEventListener("keydown", dismiss, true);
  if (document.body) show();
  else window.addEventListener("DOMContentLoaded", show);
})();
// -------------------------------------------------------------------------

// ===================== i18n =====================
const I18N = {
  en: {
    "nav.findimage": "FindImage",
    "nav.editor": "Editor",
    "nav.clave": "Clave",
    "nav.lang_title": "Switch language (English / 中文)",
    "nav.theme_title": "Toggle dark / light theme",
    "fi.backend": "Run settings",
    "fi.auto": "Auto",
    "fi.manual": "Manual",
    "fi.task": "Task",
    "fi.auto_fit": "Auto FIT",
    "fi.auto_refine": "REFINE",
    "fi.auto_shape": "SHAPE",
    "fi.auto_feasibility": "FEASIBILITY",
    "fi.auto_verify": "VERIFY",
    "fi.hint_fit": "Find the lowest Loss. Detect and scan movable subhalos.",
    "fi.hint_refine": "Improve an existing fit within the original bounds.",
    "fi.hint_shape": "Explore joint models or scan one or two axes.",
    "fi.shape_view": "SHAPE mode",
    "fi.shape_corner": "All parameters · Corner",
    "fi.shape_profile": "1D / 2D profile",
    "fi.shape_trials": "Joint checks",
    "fi.shape_open": "Open saved SHAPE",
    "fi.shape_saved": "View a .npz or .json file without a new run.",
    "fi.corner_open": "Open corner map ↗",
    "fi.corner_file": "Offline HTML",
    "fi.shape_file": "Models .npz",
    "fi.shape_count": "{0} joint models",
    "fi.pairs": "Pairs",
    "fi.hint_feasibility": "Stop at the first model within the q limit.",
    "fi.hint_verify": "Check images and magnifications for a fixed model.",
    "fi.auto_plan": "Run preview",
    "fi.auto_select": "Select model files to preview the method and search sizes.",
    "fi.auto_loading": "Reading the model…",
    "fi.auto_why": "GLADE selects the device, optimizer and search sizes. Your model bounds and image thresholds stay in force.",
    "fi.dims": "{0} free parameters",
    "fi.population": "Population",
    "fi.budget": "Global evaluations",
    "fi.grid": "Subhalo grid",
    "fi.batch": "Batch limit",
    "fi.starts": "Alignment starts",
    "fi.steps": "Initial grid",
    "fi.depth": "Refinement steps",
    "fi.discovery": "Candidates",
    "fi.iter_limit": "Generations",
    "fi.seed": "Starting model",
    "fi.optional": "optional",
    "fi.previous": "Use last result",
    "fi.open_seed": "Load file",
    "fi.seed_hint": "Fixed .dat, best_params.txt or JSON",
    "fi.seed_need": "Select the original model with free parameters and load a starting model.",
    "fi.centers": "Lens center limits",
    "fi.center_note": "Radius in mas from the observation origin, at ({0}, {1}) arcsec in the model. Leave blank for no extra limit.",
    "fi.no_limit": "No limit",
    "fi.image_grid": "Image grid level",
    "fi.clear": "Clear",
    "fi.axis_x": "Parameter X",
    "fi.axis_y": "Parameter Y",
    "fi.one_axis": "1D only",
    "fi.q_limit": "Maximum q",
    "fi.q_hint": "q is the largest position or absolute magnification error across images, in σ.",
    "fi.profile_plot": "Feasible region",
    "fi.verified": "Feasible model found",
    "fi.not_found": "No feasible model found",
    "fi.unstable": "Unstable solution",
    "fi.witness": "Model .dat",
    "fi.report": "Report",
    "fi.plan_file": "Plan",
    "fi.params": "Parameters",
    "fi.archive": "Solutions",
    "fi.closest": "No model passed every check. Closest candidate: {0}.",
    "fi.failed_check": "This model fails the image check: {0}.",
    "fi.check_missing_images": "only {0} of {1} images form",
    "fi.check_extra_images": "{2} extra image(s)",
    "fi.check_unstable": "the checks disagree about the images",
    "fi.check_unverified": "the image check did not finish",
    "fi.check_invalid_loss": "the Loss rejects it",
    "fi.check_physical_invalid": "outside the parameter limits",
    "fi.ill": "Ill-conditioned solution: valid, but the source lies only {0} µas outside a caustic. A tiny change of the model adds two images.",
    "fi.mcmc_sub": "emcee only",
    "fi.mcmcgpu_sub": "emcee · batched CUDA",
    "fi.select": "Select .dat files",
    "fi.run": "▶ Run",
    "fi.term_title": "Terminal output",
    "fi.term_title_job": "Terminal output — job {0} ({1})",
    "fi.no_files": "No files in InputFiles/. Create some in the Editor.",
    "fi.none_selected": "No files selected",
    "fi.n_selected": "{0} file(s): {1}",
    "fi.run_failed": "Run failed",
    "fi.cfg_errors": "Cannot run — configuration errors",
    "fi.missing_basics": "Missing basic values — use defaults?",
    "fi.defaults_intro": "These basic variables were not provided and will use defaults:",
    "fi.defaults_q": "Continue with these defaults?",
    "fi.state_running": "running",
    "fi.state_done": "done",
    "fi.loss": "loss",
    "fi.iters": "{0} iters",
    "fi.mcmc_accept": "MCMC accept {0} ({1} samples)",
    "fi.stream_error": "stream error",
    "fi.fig_result": "Result",
    "fi.fig_corner": "MCMC corner",
    "fi.fig_trace": "MCMC trace",
    // --- V0.7 pipeline settings ---
    "fi.settings_title": "Backend / pipeline settings",
    "fi.settings_head": "Pipeline settings",
    "fi.sec_backend": "Backend",
    "fi.sec_purpose": "Purpose",
    "fi.sec_optimizer": "Optimizer",
    "fi.backend_cpu": "CPU",
    "fi.backend_gpu": "GPU",
    "fi.engine_glafic": "glafic",
    "fi.engine_rhon": "Rhongomyniad",
    "fi.hint_cpu": "glafic engine · multiprocess CPU",
    "fi.hint_gpu": "Rhongomyniad engine · batched CUDA (point-source)",
    "fi.purpose_calcimage": "Calcimage",
    "fi.purpose_optimize": "Optimize",
    "fi.purpose_mcmc": "MCMC-only",
    "fi.hint_calcimage": "Compute images at representative values, without optimizing.",
    "fi.hint_optimize": "Search the parameters to fit the observations.",
    "fi.hint_mcmc": "Sample the posterior only (no DE).",
    "fi.opt_amoeba": "amoeba",
    "fi.opt_de": "DE",
    "fi.opt_cmaes": "BIPOP-CMA-ES",
    "fi.opt_jso": "jSO",
    "fi.hint_amoeba": "glafic native downhill simplex.",
    "fi.hint_de": "Differential Evolution.",
    "fi.hint_cmaes": "BIPOP restart CMA-ES.",
    "fi.hint_jso": "jSO — adaptive Differential Evolution.",
    "fi.opt_hybrid": "Hybrid",
    "fi.opt_substructure": "Substructure",
    "fi.hint_hybrid": "CMA-ES with differentiable point-source refinement and a full image check.",
    "fi.hint_substructure": "Scan perturber positions, then fit all free parameters together.",
    "fi.save": "Save",
    "fi.state_interrupted": "interrupted",
    "fi.state_error": "error",
    "fi.state_ended": "ended",
    "fi.state_autosaved": "running · autosaved at iteration {0} · loss {1}",
    "fi.state_autosaved_nl": "running · autosaved at iteration {0}",
    "fi.resume": "\u27f2 Resume",
    "fi.resume_open": "\u27f2 Resume\u2026",
    "fi.resume_title": "Resume an interrupted run",
    "fi.resume_hint": "Continue an interrupted run from its last autosave",
    "fi.resume_action": "Resume",
    "fi.resume_running": "running",
    "fi.resume_failed": "Resume failed",
    "fi.resume_none": "No interrupted run with an autosave was found.",
    "fi.last_autosave": "last autosave",
    "fi.autosave_iter": "iteration {0}",
    "fi.resumed_n": "resumed {0}\u00d7",
    "fi.provisional": "provisional (autosave at iteration {0})",
    "common.refresh": "Refresh",
    "common.cancel": "Cancel",
    "common.ok": "OK",
    "common.save": "Save",
    "common.confirm": "Confirm",
    "common.delete": "Delete",
    "ed.explorer": "Explorer",
    "ed.template": "Template",
    "ed.explorer_head": "Explorer · InputFiles",
    "ed.templates_head": "Templates",
    "ed.new_file": "New file",
    "ed.new_folder": "New folder",
    "ed.delete": "🗑 Delete",
    "ed.save": "💾 Save",
    "ctx.open": "Open",
    "ctx.new_file": "New file…",
    "ctx.new_folder": "New folder…",
    "ctx.import": "Import glafic → glade…",
    "ctx.export": "Export glade → glafic…",
    "ctx.import_clave": "Import to Clave",
    "ctx.rename": "Rename…",
    "ctx.delete": "Delete",
    "ctx.delete_folder": "Delete folder",
    "ctx.copy": "Copy",
    "ctx.paste": "Paste",
    "ed.prompt_new_file": "New file name",
    "ed.prompt_new_folder": "New folder name",
    "ed.prompt_rename": "Rename",
    "ed.prompt_export": "Export to glafic — output name",
    "ed.confirm_delete_title": "Delete",
    "ed.delete_file_title": "Delete file",
    "ed.confirm_delete": "Delete <b>{0}</b>? This cannot be undone.",
    "ed.confirm_close_title": "Close without saving?",
    "ed.confirm_close": "<b>{0}</b> has unsaved changes.",
    "ed.imported": "Imported",
    "ed.wrote": "Wrote:",
    "ed.import_notes": "Not carried over, or different in GLADE:",
    "ed.exported": "Exported to glafic",
    "ed.export_note_opt": "Found <b>{lo, hi}</b> parameters → added a glafic <code>optimize</code> command + setopt matrix, plus <code>readobs_point</code>/<code>parprior</code> files.",
    "ed.export_note_plain": "No <b>{lo, hi}</b> parameters → findimg-only model.",
    "ed.open_first": "Open or create a file first.",
    "ed.empty_hint": "Open a file from the Explorer, or insert a Template.",
    "ed.save_failed": "Save failed: {0}",
    "ed.import_failed": "Import failed: {0}",
    "ed.export_failed": "Export failed: {0}",
    "ed.paste_failed": "Paste failed: {0}",
    "ed.clave_failed": "Import to Clave failed: {0}",
    // --- V0.7 unit settings ---
    "ed.unitsetting": "Unit settings",
    "unit.title": "Unit settings",
    "unit.profile": "Profile",
    "unit.save_as": "Save as",
    "unit.new_profile": "new profile…",
    "unit.col_category": "Category",
    "unit.col_unit": "Unit",
    "unit.fixed_note": "Fixed units (not adjustable)",
    "unit.custom_note": "Custom {lo, hi} variables are dimensionless — they take the unit of wherever they are inserted.",
    "unit.cat.mass": "Lens masses",
    "unit.cat.obs_pos": "Observed image positions",
    "unit.cat.comp_pos": "Component positions & scale radii",
    "unit.cat.src_pos": "Source position",
    "unit.fixed.velocity": "Velocity dispersion",
    "unit.fixed.angle": "Angles",
    "unit.fixed.grid": "Grid",
    "unit.fixed.center_offset": "Center offset",
    "unit.fixed.time_delay": "Time delay",
    "unit.save_failed": "Save failed: {0}",
    "unit.name_required": "Please enter a profile name.",
    // --- V0.8 settings dialog / cost function ---
    "ed.settings": "Settings",
    "set.title": "Settings",
    "set.nav_unit": "Unit Setting",
    "set.nav_costfn": "Cost Function",
    "set.presets": "Presets",
    "set.name": "Preset name",
    "set.target": "Apply as",
    "set.target_tip": "Loss is the default cost function; Loss_1 / Loss_2 / Loss_3 are used by fine_tuning round 1 / 2 / 3.",
    "set.mode": "mode",
    "set.nofile": "no file open",
    "set.new": "New preset",
    "set.restore": "Restore built-in presets",
    "set.restore_confirm": "Restore the built-in cost-function presets? Built-ins with the same name are overwritten.",
    "set.delete_confirm": "Delete preset {0}?",
    "set.builtin": "built-in",
    "set.active": "active",
    "set.validate": "Validate",
    "set.name_required": "preset name required",
    "set.saved_nofile": "preset saved and activated; open a .dat to insert it",
    "set.discard_confirm": "Discard unsaved changes in the editor?",
    "set.ok_value": "OK: Loss = {0}",
    "set.grip_hdr": "Drag to resize the variable list \u00b7 double-click to restore the default size",
    "set.grip_dlg": "Drag to resize the editor and the dialog \u00b7 double-click to restore",
    "set.grip_col": "Drag to resize this column \u00b7 double-click to restore the default size",
    "set.grip_edge": "Drag to resize the dialog \u00b7 double-click to restore the default size",
  },
  zh: {
    "nav.findimage": "找像",
    "nav.editor": "编辑器",
    "nav.clave": "Clave",
    "nav.lang_title": "切换语言 (English / 中文)",
    "nav.theme_title": "切换深色 / 浅色主题",
    "fi.backend": "运行设置",
    "fi.auto": "Auto",
    "fi.manual": "Manual",
    "fi.task": "自动任务",
    "fi.hint_fit": "寻找最低 Loss，自动识别并扫描位置可变的子晕。",
    "fi.hint_refine": "从已有解出发，在原参数范围内精修。",
    "fi.hint_shape": "看全参数角图，或扫描一维区间和二维可行域。",
    "fi.shape_view": "SHAPE 方式",
    "fi.shape_corner": "全参数角图 · Corner",
    "fi.shape_profile": "指定一维或二维扫描",
    "fi.shape_trials": "联合采样预算",
    "fi.shape_open": "打开已存 SHAPE",
    "fi.shape_saved": "读取 .npz 或 .json，无需重新拟合。",
    "fi.corner_open": "打开交互角图 ↗",
    "fi.corner_file": "离线角图 HTML",
    "fi.shape_file": "高维模型 .npz",
    "fi.shape_count": "{0} 组联合解",
    "fi.pairs": "参数对",
    "fi.hint_feasibility": "找到第一个满足 q 上限的解就停止。",
    "fi.hint_verify": "复核固定模型的像位置和放大率。",
    "fi.auto_plan": "运行预览",
    "fi.auto_select": "选择模型文件后，这里会显示自动选定的方法和搜索参数。",
    "fi.auto_loading": "正在读取模型…",
    "fi.auto_why": "GLADE 自动选择设备、算法和搜索规模，保留模型范围和像筛选阈值。",
    "fi.dims": "{0} 个自由参数",
    "fi.population": "初始种群",
    "fi.budget": "全局评估上限",
    "fi.grid": "子晕位置网格",
    "fi.batch": "单批上限",
    "fi.starts": "对齐起点",
    "fi.steps": "初始网格",
    "fi.depth": "精修步数",
    "fi.discovery": "候选数",
    "fi.iter_limit": "代数上限",
    "fi.seed": "起始模型",
    "fi.optional": "可选",
    "fi.previous": "使用上次结果",
    "fi.open_seed": "导入文件",
    "fi.seed_hint": "支持固定模型 .dat、best_params.txt 或 JSON",
    "fi.seed_need": "请选择带自由参数范围的原始模型，再导入一个已有解。",
    "fi.centers": "主透镜中心偏移上限",
    "fi.center_note": "填写各分量到观测原点的最大距离，单位 mas。原点在模型中为 ({0}, {1}) 角秒。留空沿用原模型。",
    "fi.no_limit": "不额外限制",
    "fi.image_grid": "求像网格层级",
    "fi.clear": "清除",
    "fi.axis_x": "参数 X",
    "fi.axis_y": "参数 Y",
    "fi.one_axis": "只扫一维",
    "fi.q_limit": "q 上限",
    "fi.q_hint": "q 取各个像的位置偏差和绝对放大率偏差中最大的一个，以 σ 为单位。",
    "fi.profile_plot": "可行域",
    "fi.verified": "找到可行解",
    "fi.not_found": "本轮未找到可行解",
    "fi.unstable": "解不稳定",
    "fi.witness": "模型 .dat",
    "fi.report": "结果报告",
    "fi.plan_file": "运行方案",
    "fi.params": "最佳参数",
    "fi.archive": "候选解",
    "fi.closest": "没有模型通过全部检查。最接近的候选：{0}。",
    "fi.failed_check": "这个模型没有通过求像检查：{0}。",
    "fi.check_missing_images": "只形成 {0} 个像，应有 {1} 个",
    "fi.check_extra_images": "多出 {2} 个像",
    "fi.check_unstable": "几次检查得到的像不一致",
    "fi.check_unverified": "求像检查没有完成",
    "fi.check_invalid_loss": "被 Loss 判为无效",
    "fi.check_physical_invalid": "超出参数限制",
    "fi.ill": "病态解：解有效，但源离焦散线只有 {0} 微角秒，模型稍有变化就会多出一对像。",
    "fi.mcmc_sub": "仅 emcee",
    "fi.mcmcgpu_sub": "emcee · 批量 CUDA",
    "fi.select": "选择 .dat 文件",
    "fi.run": "▶ 运行",
    "fi.term_title": "终端输出",
    "fi.term_title_job": "终端输出 — 任务 {0} ({1})",
    "fi.no_files": "InputFiles/ 中没有文件,请在编辑器中创建。",
    "fi.none_selected": "未选择文件",
    "fi.n_selected": "{0} 个文件: {1}",
    "fi.run_failed": "运行失败",
    "fi.cfg_errors": "无法运行 — 配置错误",
    "fi.missing_basics": "缺少基础变量 — 使用默认值?",
    "fi.defaults_intro": "以下基础变量未提供,将使用默认值:",
    "fi.defaults_q": "继续使用这些默认值吗?",
    "fi.state_running": "运行中",
    "fi.state_done": "完成",
    "fi.loss": "损失",
    "fi.iters": "{0} 次迭代",
    "fi.mcmc_accept": "MCMC 接受率 {0} ({1} 个样本)",
    "fi.stream_error": "流错误",
    "fi.fig_result": "结果",
    "fi.fig_corner": "MCMC 角图",
    "fi.fig_trace": "MCMC 迹线",
    // --- V0.7 管线设置 ---
    "fi.settings_title": "后端 / 管线设置",
    "fi.settings_head": "管线设置",
    "fi.sec_backend": "后端",
    "fi.sec_purpose": "用途",
    "fi.sec_optimizer": "优化器",
    "fi.backend_cpu": "CPU",
    "fi.backend_gpu": "GPU",
    "fi.engine_glafic": "glafic",
    "fi.engine_rhon": "Rhongomyniad",
    "fi.hint_cpu": "glafic 引擎 · 多进程 CPU",
    "fi.hint_gpu": "Rhongomyniad 引擎 · 批量 CUDA(点源)",
    "fi.purpose_calcimage": "计算像",
    "fi.purpose_optimize": "优化",
    "fi.purpose_mcmc": "仅 MCMC",
    "fi.hint_calcimage": "在代表值处直接计算像,不进行优化。",
    "fi.hint_optimize": "搜索参数以拟合观测。",
    "fi.hint_mcmc": "仅采样后验(不做 DE)。",
    "fi.opt_amoeba": "amoeba",
    "fi.opt_de": "DE",
    "fi.opt_cmaes": "BIPOP-CMA-ES",
    "fi.opt_jso": "jSO",
    "fi.hint_amoeba": "glafic 原生下山单纯形。",
    "fi.hint_de": "差分进化。",
    "fi.hint_cmaes": "BIPOP 重启 CMA-ES。",
    "fi.hint_jso": "jSO — 自适应差分进化。",
    "fi.opt_hybrid": "混合搜索",
    "fi.opt_substructure": "子结构搜索",
    "fi.hint_hybrid": "CMA-ES 搜索，自动微分精修点源模型，全场复核。",
    "fi.hint_substructure": "先扫描扰动体位置，再联合拟合全部自由参数。",
    "fi.save": "保存",
    "fi.state_interrupted": "已中断",
    "fi.state_error": "错误",
    "fi.state_ended": "已结束",
    "fi.state_autosaved": "运行中 · 已在第 {0} 次迭代自动保存 · 损失 {1}",
    "fi.state_autosaved_nl": "运行中 · 已在第 {0} 次迭代自动保存",
    "fi.resume": "\u27f2 恢复运行",
    "fi.resume_open": "\u27f2 恢复运行\u2026",
    "fi.resume_title": "从断点继续",
    "fi.resume_hint": "从上次自动保存的断点继续一个中断的运行",
    "fi.resume_action": "恢复",
    "fi.resume_running": "运行中",
    "fi.resume_failed": "恢复失败",
    "fi.resume_none": "没有找到可恢复的运行(需要存在自动保存的断点)。",
    "fi.last_autosave": "上次自动保存",
    "fi.autosave_iter": "第 {0} 次迭代",
    "fi.resumed_n": "已恢复 {0} 次",
    "fi.provisional": "临时结果(第 {0} 次迭代的自动保存)",
    "common.refresh": "刷新",
    "common.cancel": "取消",
    "common.ok": "确定",
    "common.save": "保存",
    "common.confirm": "确认",
    "common.delete": "删除",
    "ed.explorer": "资源管理器",
    "ed.template": "模板",
    "ed.explorer_head": "资源管理器 · InputFiles",
    "ed.templates_head": "模板",
    "ed.new_file": "新建文件",
    "ed.new_folder": "新建文件夹",
    "ed.delete": "🗑 删除",
    "ed.save": "💾 保存",
    "ctx.open": "打开",
    "ctx.new_file": "新建文件…",
    "ctx.new_folder": "新建文件夹…",
    "ctx.import": "导入 glafic → glade…",
    "ctx.export": "导出 glade → glafic…",
    "ctx.import_clave": "导入到 Clave",
    "ctx.rename": "重命名…",
    "ctx.delete": "删除",
    "ctx.delete_folder": "删除文件夹",
    "ctx.copy": "复制",
    "ctx.paste": "粘贴",
    "ed.prompt_new_file": "新文件名",
    "ed.prompt_new_folder": "新文件夹名",
    "ed.prompt_rename": "重命名",
    "ed.prompt_export": "导出到 glafic — 输出名",
    "ed.confirm_delete_title": "删除",
    "ed.delete_file_title": "删除文件",
    "ed.confirm_delete": "删除 <b>{0}</b>?此操作不可撤销。",
    "ed.confirm_close_title": "不保存直接关闭?",
    "ed.confirm_close": "<b>{0}</b> 有未保存的更改。",
    "ed.imported": "已导入",
    "ed.wrote": "已写入:",
    "ed.import_notes": "未能带过来、或在 GLADE 中含义不同的内容:",
    "ed.exported": "已导出到 glafic",
    "ed.export_note_opt": "检测到 <b>{lo, hi}</b> 参数 → 已添加 glafic <code>optimize</code> 命令 + setopt 矩阵,以及 <code>readobs_point</code>/<code>parprior</code> 文件。",
    "ed.export_note_plain": "没有 <b>{lo, hi}</b> 参数 → 仅 findimg 模型。",
    "ed.open_first": "请先打开或创建一个文件。",
    "ed.empty_hint": "从资源管理器打开文件,或插入模板。",
    "ed.save_failed": "保存失败: {0}",
    "ed.import_failed": "导入失败: {0}",
    "ed.export_failed": "导出失败: {0}",
    "ed.paste_failed": "粘贴失败: {0}",
    "ed.clave_failed": "导入 Clave 失败: {0}",
    // --- V0.7 单位设置 ---
    "ed.unitsetting": "单位设置",
    "unit.title": "单位设置",
    "unit.profile": "配置",
    "unit.save_as": "另存为",
    "unit.new_profile": "新配置…",
    "unit.col_category": "类别",
    "unit.col_unit": "单位",
    "unit.fixed_note": "固定单位(不可调整)",
    "unit.custom_note": "自定义 {lo, hi} 变量无量纲 —— 取决于插入位置对应的单位。",
    "unit.cat.mass": "透镜质量",
    "unit.cat.obs_pos": "观测像位置",
    "unit.cat.comp_pos": "组件位置与尺度半径",
    "unit.cat.src_pos": "源位置",
    "unit.fixed.velocity": "速度弥散",
    "unit.fixed.angle": "角度",
    "unit.fixed.grid": "网格",
    "unit.fixed.center_offset": "中心偏移",
    "unit.fixed.time_delay": "时间延迟",
    "unit.save_failed": "保存失败: {0}",
    "unit.name_required": "请输入配置名称。",
    // --- V0.8 设置对话框 / 损失函数 ---
    "ed.settings": "设置",
    "set.title": "设置",
    "set.nav_unit": "单位设置",
    "set.nav_costfn": "损失函数",
    "set.presets": "预设",
    "set.name": "预设名",
    "set.target": "写入变量",
    "set.target_tip": "Loss 为默认损失函数;Loss_1 / Loss_2 / Loss_3 分别用于 fine_tuning 第 1 / 2 / 3 轮。",
    "set.mode": "模式",
    "set.nofile": "未打开文件",
    "set.new": "新建预设",
    "set.restore": "恢复内置预设",
    "set.restore_confirm": "恢复内置的损失函数预设?同名的内置预设将被覆盖。",
    "set.delete_confirm": "删除预设 {0}？",
    "set.builtin": "内置",
    "set.active": "当前",
    "set.validate": "校验",
    "set.name_required": "请填写预设名。",
    "set.saved_nofile": "预设已保存并启用;打开一个 .dat 文件后即可写入。",
    "set.discard_confirm": "放弃编辑器中未保存的修改？",
    "set.ok_value": "OK: Loss = {0}",
    "set.grip_hdr": "拖动调整变量清单高度（窗口高度不变） \u00b7 双击恢复默认尺寸",
    "set.grip_dlg": "拖动同时调整编辑器与窗口的高度 \u00b7 双击恢复默认尺寸",
    "set.grip_col": "拖动在相邻两栏之间分配宽度（窗口宽度不变） \u00b7 双击恢复默认尺寸",
    "set.grip_edge": "拖动调整整个窗口的宽度 \u00b7 双击恢复默认尺寸",
  },
};
let LANG = localStorage.getItem("glade_lang") || "en";
if (!(LANG in I18N)) LANG = "en";
const t = (key) => (I18N[LANG] && I18N[LANG][key]) ?? I18N.en[key] ?? key;
const fmt = (s, ...args) => s.replace(/\{(\d+)\}/g, (m, i) => args[+i] ?? m);

function applyLang() {
  document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  $("#btn-lang").textContent = LANG === "zh" ? "中文" : "EN";
  // refresh dynamic texts
  FindImage.refreshTexts && FindImage.refreshTexts();
  Settings.refreshTexts && Settings.refreshTexts();
  const empty = $(".editor-empty"); if (empty) empty.textContent = t("ed.empty_hint");
}

// ===================== theme =====================
function currentTheme() { return document.documentElement.dataset.theme || "dark"; }
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("glade_theme", theme);
  $("#btn-theme").textContent = theme === "dark" ? "🌙" : "☀️";
  if (window.monaco && Editor.useMonaco) {
    monaco.editor.setTheme(theme === "light" ? "glade-light" : "glade-dark");
  }
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && body.error) || r.statusText);
  return body;
}
const apiJSON = (path, obj) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify(obj) });
// POST that never throws on a 4xx: the caller needs the error body (e.g. {error, line})
async function apiJSONFull(path, obj) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
                                body: JSON.stringify(obj) });
  const ct = r.headers.get("content-type") || "";
  let json = null;
  try { json = ct.includes("json") ? await r.json() : { error: await r.text() }; }
  catch (e) { json = null; }
  return { status: r.status, json: json || {} };
}
// escape a server-provided string before it goes through innerHTML
const esc = (v) => String(v == null ? "" : v)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

// -------- modal + context menu helpers --------
function modal({ title, bodyHTML, actions }) {
  const back = $("#modal"); $("#modal-title").textContent = title;
  $("#modal-body").innerHTML = bodyHTML;
  const ad = $("#modal-actions"); ad.innerHTML = "";
  return new Promise((resolve) => {
    const close = (v) => { back.classList.add("hidden"); resolve(v); };
    actions.forEach((a) => {
      const b = document.createElement("button");
      b.textContent = a.label; if (a.cls) b.className = a.cls;
      b.onclick = () => close(a.value);
      ad.appendChild(b);
    });
    back.classList.remove("hidden");
    const inp = $("#modal-body input");
    if (inp) { inp.focus(); inp.select();
      inp.onkeydown = (e) => { if (e.key === "Enter") { const p = actions.find(a=>a.cls&&a.cls.includes("primary")); if(p) close(p.value);} }; }
  });
}
function prompt2(title, value = "") {
  return modal({ title, bodyHTML: `<input id="m-input" value="${value.replace(/"/g,"&quot;")}" />`,
    actions: [{ label: t("common.cancel"), value: null }, { label: t("common.ok"), value: "OK", cls: "primary" }] })
    .then((v) => v === "OK" ? $("#m-input").value.trim() : null);
}
function confirm2(title, html, danger) {
  return modal({ title, bodyHTML: html, actions: [
    { label: t("common.cancel"), value: false },
    { label: danger ? t("common.delete") : t("common.confirm"), value: true, cls: danger ? "danger" : "primary" }] });
}
function ctxMenu(x, y, items) {
  const m = $("#ctxmenu"); m.innerHTML = "";
  items.forEach((it) => {
    if (it === "-") { const s = document.createElement("div"); s.className = "sep"; m.appendChild(s); return; }
    const d = document.createElement("div"); d.className = "item"; d.textContent = it.label;
    d.onclick = () => { m.classList.add("hidden"); it.action(); }; m.appendChild(d);
  });
  m.style.left = x + "px"; m.style.top = y + "px"; m.classList.remove("hidden");
}
document.addEventListener("click", () => $("#ctxmenu").classList.add("hidden"));

// ===================== page switching =====================
$$(".navtab").forEach((t) => t.onclick = () => {
  $$(".navtab").forEach((x) => x.classList.toggle("active", x === t));
  const page = t.dataset.page;
  $$("main.page").forEach((p) => p.classList.toggle("active", p.id === "page-" + page));
  if (page === "findimage") FindImage.refresh();
  if (page === "editor") Editor.ensureMonaco();
  if (page === "clave") Clave.ensure();
});

// ===================== Clave (embedded lens calculator) =====================
const Clave = {
  loaded: false,
  ensure() {
    if (this.loaded) return;
    $("#clave-frame").src = "/clave/?lang=" + LANG;
    this.loaded = true;
  },
  syncLang() {
    const frame = $("#clave-frame");
    if (this.loaded && frame && frame.contentWindow)
      frame.contentWindow.postMessage({ type: "clave-lang", lang: LANG }, "*");
  },
};

// ===================== FindImage =====================
// The two modes have separate selections. Only the active one is submitted.
const PIPELINE_KEY = "glade_pipeline";
const AUTO_TASKS = ["fit", "refine", "shape", "feasibility", "verify"];
const PIPELINE_DEFAULT = { mode: "auto", task: "fit", backend: "cpu", purpose: "optimize", optimizer: "de" };
// optimizer options per backend (amoeba is glafic-native, invalid on GPU)
function optimizersFor(backend) {
  const methods = ["de", "cmaes", "jso", "hybrid", "substructure"];
  return backend === "gpu" ? methods : ["amoeba", ...methods];
}
function loadPipeline() {
  // 1) modern key
  let raw = null;
  try { raw = JSON.parse(localStorage.getItem(PIPELINE_KEY) || "null"); } catch (e) { raw = null; }
  let p;
  if (raw && typeof raw === "object" && raw.backend) {
    p = { backend: raw.backend, purpose: raw.purpose || "optimize", optimizer: raw.optimizer || "de" };
  } else {
    // 2) migrate an old backend-selection key, if any
    const old = localStorage.getItem("glade_backend");
    const MAP = {
      cpu: { backend: "cpu", purpose: "optimize", optimizer: "de" },
      gpu: { backend: "gpu", purpose: "optimize", optimizer: "de" },
      glafic: { backend: "cpu", purpose: "optimize", optimizer: "amoeba" },
      mcmc: { backend: "cpu", purpose: "mcmc", optimizer: "de" },
      "mcmc-gpu": { backend: "gpu", purpose: "mcmc", optimizer: "de" },
    };
    p = MAP[old] || { ...PIPELINE_DEFAULT };
  }
  // normalise
  // Upgrade the old CPU/GPU preference into the Manual tab. First launch
  // after upgrade starts at Auto FIT, subsequent visits remember the choice.
  p.mode = raw?.mode === "manual" ? "manual" : "auto";
  p.task = AUTO_TASKS.includes(raw?.task) ? raw.task : "fit";
  if (p.backend !== "cpu" && p.backend !== "gpu") p.backend = "cpu";
  if (!["calcimage", "optimize", "mcmc"].includes(p.purpose)) p.purpose = "optimize";
  if (!optimizersFor(p.backend).includes(p.optimizer)) p.optimizer = "de";
  return p;
}

const FindImage = {
  pipeline: PIPELINE_DEFAULT, files: [], selected: new Set(),
  es: null, _termInfo: null, settingsOpen: false, _autosaveBusy: false,
  plan: null, planError: "", _previewSeq: 0, _selection: "",
  axes: [], qMax: 3, initial: null, initialName: "", previous: null,
  shapeCorner: true, jointSamples: "",
  centers: null, radii: {}, centerOpen: false,
  init() {
    this.pipeline = loadPipeline();
    this.savePipeline();          // persist any migrated / normalised value
    $("#fi-settings-btn").onclick = () => this.toggleSettings();
    this.renderPipeline();
    $("#fi-refresh").onclick = () => this.refresh();
    $("#fi-run").onclick = () => this.run();
    $("#fi-resume").onclick = () => this.openResumeList();
    this.refresh();
  },
  savePipeline() {
    localStorage.setItem(PIPELINE_KEY, JSON.stringify(this.pipeline));
  },
  // ---- pipeline display (in the rail) ----
  renderPipeline() {
    const p = this.pipeline;
    const box = $("#fi-pipeline"); if (!box) return;
    if (p.mode === "auto") {
      const plan = this.plan;
      box.innerHTML = `<div class="pl-node pl-backend"><div class="pl-main">Auto</div></div>` +
        `<div class="pl-bar">↓</div><div class="pl-main">${p.task.toUpperCase()}</div>` +
        (plan ? `<div class="pl-detail"><strong>${this.deviceText(plan)}</strong>` +
          `<div>${this.methodText(plan)}</div><div class="pl-sub">${fmt(t("fi.dims"), plan.dimensions)}</div></div>` : "");
      return;
    }
    const engine = p.backend === "gpu" ? t("fi.engine_rhon") : t("fi.engine_glafic");
    const backendName = p.backend === "gpu" ? t("fi.backend_gpu") : t("fi.backend_cpu");
    const purposeName = { calcimage: "fi.purpose_calcimage", optimize: "fi.purpose_optimize", mcmc: "fi.purpose_mcmc" }[p.purpose];
    const optName = "fi.opt_" + p.optimizer;
    let html =
      `<div class="pl-node pl-backend"><div class="pl-main">${backendName}</div>` +
      `<div class="pl-sub">${engine}</div></div>` +
      `<div class="pl-bar">|</div>` +
      `<div class="pl-node"><div class="pl-main">${t(purposeName)}</div></div>`;
    if (p.purpose === "optimize") {
      html += `<div class="pl-bar">|</div>` +
        `<div class="pl-node"><div class="pl-main">${t(optName)}</div></div>`;
    }
    box.innerHTML = `<div class="pl-mode">Manual</div>` + html;
  },
  // ---- settings panel (over the terminal) ----
  toggleSettings() {
    this.settingsOpen = !this.settingsOpen;
    $("#fi-settings-btn").setAttribute("aria-expanded", String(this.settingsOpen));
    $("#fi-settings-btn").classList.toggle("active", this.settingsOpen);
    $("#fi-terminal-wrap").classList.toggle("hidden", this.settingsOpen);
    $("#fi-settings-panel").classList.toggle("hidden", !this.settingsOpen);
    if (this.settingsOpen) this.renderSettings();
  },
  _optCard(kind, value, current, labelKey, hintKey) {
    const active = current === value ? " active" : "";
    return `<button class="setting-card${active}" aria-pressed="${current === value}" data-kind="${kind}" data-value="${value}">` +
      `<span class="sc-label">${t(labelKey)}</span>` +
      (hintKey ? `<span class="sc-hint">${t(hintKey)}</span>` : "") + "</button>";
  },
  renderSettings() {
    const p = this.pipeline;
    const panel = $("#fi-settings-panel");
    let html = `<div class="settings-head">${t("fi.settings_head")}</div>`;
    html += `<div class="settings-scroll">`;
    html += `<div class="setting-cards mode-switch">` +
      this._optCard("mode", "auto", p.mode, "fi.auto") +
      this._optCard("mode", "manual", p.mode, "fi.manual") + "</div>";
    if (p.mode === "auto") {
      html += this.autoPanel();
    } else {
      html += this.manualPanel(p);
    }
    html += `</div><div class="settings-foot">` +
      `<button id="fi-settings-save" class="run-btn">${t("fi.save")}</button></div>`;
    panel.innerHTML = html;
    $$(".setting-card", panel).forEach((c) => c.onclick = () => this._pick(c.dataset.kind, c.dataset.value));
    if (p.mode === "auto") this.wireAuto();
    $("#fi-settings-save").onclick = () => this.toggleSettings();
  },
  payload() {
    const p = this.pipeline, files = [...this.selected];
    if (p.mode === "manual") return { backend: p.backend, purpose: p.purpose, optimizer: p.optimizer, files };
    const body = { backend: "auto", task: p.task, files };
    if (p.task !== "verify" && this.initial != null) body.initial = this.initial;
    if (p.task !== "verify" && this.centers) {
      body.circles = this.centers.names.filter(n => this.radii[n] !== undefined && this.radii[n] !== "")
        .map(n => [n + ".x", n + ".y", ...this.centers.origin, Number(this.radii[n]) / 1000]);
    }
    if (p.task === "shape") {
      if (this.shapeCorner) {
        body.corner = true;
        if (this.jointSamples !== "") body.joint_samples = Number(this.jointSamples);
      } else body.axes = this.axes;
    }
    if (["shape", "feasibility"].includes(p.task)) body.q_max = this.qMax;
    return body;
  },
  deviceText(plan) {
    if (!plan.gpu_zoom) return esc(plan.backend.toUpperCase());
    if (plan.backend === "gpu") return LANG === "zh" ? "GPU 批量和局部求像" : "GPU batches & zoom";
    return LANG === "zh" ? "CPU + GPU 局部求像" : "CPU + GPU zoom";
  },
  methodText(plan) {
    const labels = { HYBRID: t("fi.opt_hybrid"), SUBSTRUCTURE: t("fi.opt_substructure"),
      SHAPE: plan.task.toUpperCase(), CALCIMAGE: "VERIFY", FINE_TUNING: "fine_tuning" };
    return esc(plan.task === "refine" ? "TRF / SLSQP" : labels[plan.algorithm] || plan.algorithm);
  },
  planText() {
    if (!this.selected.size) return t("fi.auto_select");
    if (this.planError) return `<span class="plan-error">${esc(this.planError)}</span>`;
    const plan = this.plan;
    if (!plan) return t("fi.auto_loading");
    const o = plan.options, a = plan.settings, items = [];
    const add = (key, value) => {
      if (value != null && value !== 0)
        items.push(`<span>${t("fi." + key)} <b>${esc(value)}</b></span>`);
    };
    add("population", a.CMAES_POPSIZE || (a.DE_POPSIZE && Math.max(5, a.DE_POPSIZE * plan.dimensions)));
    add("budget", o.budget ?? o.global_budget);
    add("iter_limit", a.DE_MAXITER);
    if (o.grid_size) add("grid", `${o.grid_size} × ${o.grid_size}`);
    if (plan.task === "shape" && !plan.profiles.length) {
      add("shape_trials", o.joint_samples);
      add("pairs", plan.dimensions * (plan.dimensions-1) / 2);
    }
    if (plan.task === "shape" && plan.profiles.length) add("steps", plan.profiles[0]?.length === 2 ?
      `${o.steps + 1} × ${o.steps + 1}` : o.steps + 1);
    add("batch", a.chunk_size);
    add("starts", o.alignment_starts);
    add("depth", o.deep_steps);
    add("discovery", o.discovery);
    if (plan.grid?.maxlev) add("image_grid", plan.grid.maxlev);
    for (const c of plan.circles || []) {
      items.push(`<span>${esc(c.x.slice(0,-2))} ≤ <b>${Number((c.radius*1000).toPrecision(8))} mas</b></span>`);
    }
    const title = [this.deviceText(plan), this.methodText(plan), fmt(t("fi.dims"), plan.dimensions)];
    return `<strong>${title.join(" · ")}</strong>` +
      (items.length ? `<div class="plan-values">${items.join("")}</div>` : "");
  },
  updatePreview() {
    const isAuto = this.pipeline.mode === "auto";
    const needSeed = isAuto && this.pipeline.task === "refine" && this.initial == null;
    $("#fi-run").disabled = !this.selected.size || needSeed || (isAuto && !this.plan);
    const strip = $("#fi-plan-strip");
    strip.classList.toggle("hidden", !isAuto || !this.selected.size);
    const planText = this.planText();
    strip.innerHTML = needSeed ? t("fi.seed_need") : planText;
    const summary = $("#fi-plan-summary");
    if (summary) summary.innerHTML = planText;
    this.renderPipeline();
  },
  preview() {
    const seq = ++this._previewSeq;
    clearTimeout(this._previewTimer);
    this.plan = null;
    this.planError = "";
    this.updatePreview();
    if (this.pipeline.mode !== "auto" || !this.selected.size) return;
    this._previewTimer = setTimeout(async () => {
      try {
        const res = await apiJSON("/api/run/check", this.payload());
        if (seq !== this._previewSeq) return;
        if (!res.ok) this.planError = (res.errors || []).join(" · ") || t("fi.cfg_errors");
        else {
          this.plan = res.auto_plan;
          this.centers = res.centers;
        }
      } catch (err) {
        if (seq !== this._previewSeq) return;
        this.planError = err.message;
      }
      this.updatePreview();
      this.renderAxes();
      this.renderCenters();
    }, 180);
  },
  autoPanel() {
    const task = this.pipeline.task;
    let html = `<div class="setting-section"><div class="setting-label">${t("fi.task")}</div>` +
      `<div class="setting-cards auto-tasks">` +
      AUTO_TASKS.map(k => this._optCard("task", k, task, "fi.auto_" + k, "fi.hint_" + k)).join("") +
      `</div></div>`;
    if (task === "shape" || task === "feasibility") {
      if (task === "shape") {
        html += `<form class="auto-controls auto-seed" action="/api/shape/view" method="post" enctype="multipart/form-data" target="_blank" rel="noopener">` +
          `<input type="file" class="hidden" id="fi-shape-read" name="shape" accept=".npz,.json">` +
          `<button type="button" class="mini-btn" id="fi-shape-open">${t("fi.shape_open")}</button>` +
          `<span class="sc-hint">${t("fi.shape_saved")}</span></form>`;
      }
      html += `<div class="auto-controls"><div class="auto-fields">` +
        (task === "shape" ? `<label>${t("fi.shape_view")}<select id="fi-shape-mode">` +
          `<option value="corner" ${this.shapeCorner ? "selected" : ""}>${t("fi.shape_corner")}</option>` +
          `<option value="profile" ${this.shapeCorner ? "" : "selected"}>${t("fi.shape_profile")}</option></select></label>` : "") +
        (task === "shape" && this.shapeCorner ? `<label>${t("fi.shape_trials")}<input id="fi-joint-samples" type="number" min="0" step="1" placeholder="Auto" value="${esc(this.jointSamples)}"></label>` : "") +
        (task === "shape" && !this.shapeCorner ? `<label>${t("fi.axis_x")}<select id="fi-axis-x"></select></label>` +
        `<label>${t("fi.axis_y")}<select id="fi-axis-y"></select></label>` : "") +
        `<label>${t("fi.q_limit")}<input id="fi-q-max" type="number" min="0" step="any" value="${esc(this.qMax)}"></label>` +
        `</div><div class="sc-hint">${t("fi.q_hint")}</div></div>`;
    }
    if (task !== "verify") {
      html += `<div class="auto-controls"><div class="auto-seed"><strong>${t("fi.seed")}` +
        (task === "refine" ? "" : ` · ${t("fi.optional")}`) + `</strong>` +
        `<input id="fi-seed-file" class="hidden" type="file" accept=".dat,.json,.txt"><button id="fi-load-seed" class="mini-btn">${t("fi.open_seed")}</button>` +
        (this.previous ? `<button id="fi-use-seed" class="mini-btn">${t("fi.previous")}</button>` : "") +
        `<span class="sc-hint">${esc(this.initialName || t("fi.seed_hint"))}</span>` +
        (this.initial != null ? `<button id="fi-clear-seed" class="mini-btn">${t("fi.clear")}</button>` : "") +
        "</div>" + (task === "refine" && this.initial == null ?
          `<div class="sc-hint">${t("fi.seed_need")}</div>` : "") + "</div>";
    }
    return html + `<div id="fi-centers"></div><div class="auto-preview"><div class="setting-label">${t("fi.auto_plan")}</div>` +
      `<div id="fi-plan-summary" aria-live="polite">${this.planText()}</div>` +
      `<div class="sc-hint">${t("fi.auto_why")}</div></div>`;
  },
  renderAxes() {
    const x = $("#fi-axis-x"), y = $("#fi-axis-y");
    if (!x || !y) return;
    const labels = this.plan?.labels || [];
    const option = a => `<option value="${esc(a)}">${esc(a)}</option>`;
    const chosen = this.axes[0] || this.plan?.profiles?.[0]?.[0];
    x.innerHTML = labels.map(option).join("");
    x.value = chosen || "";
    y.innerHTML = `<option value="">${t("fi.one_axis")}</option>` +
      labels.filter(a => a !== chosen).map(option).join("");
    y.value = this.axes[1] || "";
    x.disabled = !labels.length;
    y.disabled = labels.length < 2;
    x.onchange = y.onchange = () => {
      this.axes = y.value && y.value !== x.value ? [x.value, y.value] : [x.value];
      this.preview();
    };
  },
  wireAuto() {
    this.renderAxes();
    this.renderCenters();
    const mode = $("#fi-shape-mode"), count = $("#fi-joint-samples"), read = $("#fi-shape-read");
    if (mode) mode.onchange = () => {
      this.shapeCorner = mode.value === "corner";
      this.preview();
      this.renderSettings();
    };
    if (count) count.oninput = () => { this.jointSamples = count.value; this.preview(); };
    if (read) {
      $("#fi-shape-open").onclick = () => read.click();
      read.onchange = () => { if (read.files.length) read.form.requestSubmit(); };
    }
    const q = $("#fi-q-max");
    if (q) q.oninput = () => { this.qMax = q.value; this.preview(); };
    const input = $("#fi-seed-file");
    if (!input) return;
    const setSeed = (data, name) => {
      this.initial = data;
      this.initialName = name;
      this.preview();
      this.renderSettings();
    };
    $("#fi-load-seed").onclick = () => input.click();
    input.onchange = async () => {
      const file = input.files[0];
      if (file) setSeed(await file.text(), file.name);
    };
    if ($("#fi-use-seed")) $("#fi-use-seed").onclick = () => setSeed(this.previous.fitted, this.previous.jobId);
    if ($("#fi-clear-seed")) $("#fi-clear-seed").onclick = () => setSeed(null, "");
  },
  renderCenters() {
    const area = $("#fi-centers"), fields = this.centers;
    if (!area) return;
    if (!fields?.names?.length || this.pipeline.task === "verify") {
      area.replaceChildren();
      return;
    }
    // A preview can finish during a keystroke. Keep the focused field intact.
    if (area.contains(document.activeElement)) return;
    const inputs = fields.names.map(n => `<label>${esc(n)} (mas)` +
      `<input type="number" min="0" step="any" data-center="${esc(n)}" placeholder="${t("fi.no_limit")}" ` +
      `value="${esc(this.radii[n] ?? "")}"></label>`).join("");
    area.innerHTML = `<details class="auto-controls" ${this.centerOpen ? "open" : ""}>` +
      `<summary>${t("fi.centers")} · ${t("fi.optional")}</summary>` +
      `<p class="sc-hint">${fmt(t("fi.center_note"), ...fields.origin.map(esc))}</p>` +
      `<div class="auto-fields">${inputs}</div></details>`;
    $("details", area).ontoggle = e => { this.centerOpen = e.target.open; };
    $$("input", area).forEach(field => field.oninput = () => {
      this.radii[field.dataset.center] = field.value;
      this.preview();
    });
  },
  manualPanel(p) {
    let html = "";
    html += `<div class="setting-section"><div class="setting-label">${t("fi.sec_backend")}</div>` +
      `<div class="setting-cards">` +
      this._optCard("backend", "cpu", p.backend, "fi.backend_cpu", "fi.hint_cpu") +
      this._optCard("backend", "gpu", p.backend, "fi.backend_gpu", "fi.hint_gpu") +
      `</div></div>`;
    // Row 2: purpose
    html += `<div class="setting-section"><div class="setting-label">${t("fi.sec_purpose")}</div>` +
      `<div class="setting-cards">` +
      this._optCard("purpose", "calcimage", p.purpose, "fi.purpose_calcimage", "fi.hint_calcimage") +
      this._optCard("purpose", "optimize", p.purpose, "fi.purpose_optimize", "fi.hint_optimize") +
      this._optCard("purpose", "mcmc", p.purpose, "fi.purpose_mcmc", "fi.hint_mcmc") +
      `</div></div>`;
    // Row 3: optimizer (only for purpose = optimize)
    if (p.purpose === "optimize") {
      html += `<div class="setting-section"><div class="setting-label">${t("fi.sec_optimizer")}</div>` +
        `<div class="setting-cards">` +
        optimizersFor(p.backend).map((o) => this._optCard("optimizer", o, p.optimizer, "fi.opt_" + o, "fi.hint_" + o)).join("") +
        `</div></div>`;
    }
    return html;
  },
  _pick(kind, value) {
    const p = this.pipeline;
    if (kind === "mode" || kind === "task") {
      p[kind] = value;
      this.preview();
    } else if (kind === "backend") {
      p.backend = value;
      // amoeba is invalid on GPU -> fall back to DE
      if (!optimizersFor(p.backend).includes(p.optimizer)) p.optimizer = "de";
    } else if (kind === "purpose") {
      p.purpose = value;
    } else if (kind === "optimizer") {
      p.optimizer = value;
    }
    this.savePipeline();          // auto-persist on every change
    this.renderSettings();
    this.renderPipeline();
  },
  async refresh() {
    this.tree = await api("/api/files/tree");
    this.render();
  },
  refreshTexts() {
    this.updateSummary();
    this.renderPipeline();
    if (this.settingsOpen) this.renderSettings();
    if (this._termInfo) {
      $("#term-title").textContent =
        fmt(t("fi.term_title_job"), this._termInfo.jobId, this._termInfo.terminal);
    }
    const empty = $("#fi-filelist .filelist-empty");
    if (empty) empty.textContent = t("fi.no_files");
  },
  render() {
    const list = $("#fi-filelist"); list.innerHTML = "";
    if (!this.tree || !(this.tree.children || []).length) {
      list.innerHTML = `<div class="filelist-empty" style="padding:10px;color:var(--fg-dim);font-size:12px">${t("fi.no_files")}</div>`;
      return this.updateSummary();
    }
    // prune selections that no longer exist
    const present = new Set(); (function walk(n){ n.type === "dir" ? (n.children||[]).forEach(walk) : present.add(n.path); })(this.tree);
    [...this.selected].forEach((p) => { if (!present.has(p)) this.selected.delete(p); });
    list.appendChild(this._node(this.tree, true));
    this.updateSummary();
  },
  _node(node, isRoot) {
    const wrap = document.createElement("div");
    if (node.type === "dir") {
      const row = document.createElement("div");
      row.className = "tree-row" + (isRoot ? " open" : "");
      row.innerHTML = `<span class="twisty">▶</span><span class="ico">${isRoot ? "🗁" : "🗀"}</span><span class="label">${node.name}</span>`;
      const kids = document.createElement("div");
      kids.className = "tree-children" + (isRoot ? " open" : "");
      (node.children || []).forEach((c) => kids.appendChild(this._node(c, false)));
      row.onclick = () => { row.classList.toggle("open"); kids.classList.toggle("open"); };
      wrap.appendChild(row); wrap.appendChild(kids);
    } else {
      const row = document.createElement("label"); row.className = "tree-row";
      row.innerHTML = `<input type="checkbox" class="fcheck" ${this.selected.has(node.path) ? "checked" : ""}/>` +
        `<span class="ico">📄</span><span class="label">${node.name}</span>`;
      row.querySelector("input").onchange = (e) => {
        if (e.target.checked) this.selected.add(node.path); else this.selected.delete(node.path);
        this.updateSummary();
      };
      wrap.appendChild(row);
    }
    return wrap;
  },
  updateSummary() {
    const n = this.selected.size;
    $("#fi-summary").textContent = n ? fmt(t("fi.n_selected"), n, [...this.selected].join(", "))
                                     : t("fi.none_selected");
    const selection = JSON.stringify([...this.selected]);
    if (selection !== this._selection) {
      this._selection = selection;
      this.axes = [];
      this.centers = null;
      this.radii = {};
      this.centerOpen = false;
      this.initial = null;
      this.initialName = "";
    }
    this.preview();
    if (this.settingsOpen) this.renderSettings();
  },
  async run() {
    const payload = this.payload();
    let res;
    try { res = await apiJSON("/api/run", payload); }
    catch (e) { return modal({ title: t("fi.run_failed"), bodyHTML: `<div class="errlist">${esc(e.message)}</div>`,
      actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] }); }

    if (res.errors && res.errors.length) {
      return modal({ title: t("fi.cfg_errors"), actions: [{ label: t("common.ok"), value: 1, cls: "primary" }],
        bodyHTML: `<div class="errlist">${res.errors.map((e) => "✗ " + esc(e)).join("<br>")}</div>` });
    }
    if (res.needs_confirm) {
      const rows = Object.entries(res.defaulted)
        .map(([k, v]) => `${esc(k)} = ${esc(JSON.stringify(v))}`).join("<br>");
      const ok = await confirm2(t("fi.missing_basics"),
        `<p>${t("fi.defaults_intro")}</p>
         <div class="deflist">${rows}</div><p>${t("fi.defaults_q")}</p>`);
      if (!ok) return;
      res = await apiJSON("/api/run", { ...payload, force: true });
    }
    if (res.job_id) this.startStream(res.job_id, res.terminal);
  },
  startStream(jobId, terminal) {
    if (this.settingsOpen) this.toggleSettings();
    const term = $("#terminal"); term.textContent = "";
    $("#result-area").classList.add("hidden");
    this._termInfo = { jobId, terminal };
    $("#term-title").textContent = fmt(t("fi.term_title_job"), jobId, terminal);
    const state = $("#term-state"); state.textContent = t("fi.state_running"); state.className = "term-state running";
    if (this.es) this.es.close();
    const es = new EventSource(`/api/run/${jobId}/stream`); this.es = es;
    es.onmessage = (ev) => {
      term.textContent += ev.data + "\n"; term.scrollTop = term.scrollHeight;
      // the worker announces every finished autosave: pick up the provisional
      // figures / status mid-run (one status fetch per line, never overlapping)
      if (ev.data.indexOf("[autosave]") >= 0 && ev.data.indexOf("written") >= 0)
        this._onAutosave(jobId);
    };
    es.addEventListener("end", async () => {
      es.close();
      const st = await api(`/api/run/${jobId}/status`).catch(() => ({}));
      if (st.state === "done") {
        let txt = t("fi.state_done");
        if (st.loss != null && isFinite(st.loss)) txt += ` · ${t("fi.loss")} ${Number(st.loss).toFixed(2)}`;
        if (st.shape) txt += " · " + t("fi." + st.shape.status);
        if (st.shape?.samples) txt += " · " + fmt(t("fi.shape_count"), st.shape.samples);
        const q = st.shape?.q ?? st.research?.q;
        if (q != null) txt += " · q " + Number(q).toFixed(3);
        if (st.research?.valid === false) txt += " · " + this._checkText(st.research);
        if (st.fitted && Object.keys(st.fitted).length) {
          this.previous = { jobId, fitted: st.fitted };
          if (this.settingsOpen) this.renderSettings();
        }
        if (st.iterations) txt += " · " + fmt(t("fi.iters"), st.iterations);
        if (st.mcmc) txt += " · " + fmt(t("fi.mcmc_accept"),
          Number(st.mcmc.acceptance).toFixed(2), st.mcmc.n_samples);
        state.textContent = txt; state.className = "term-state done";
        this.showResults(jobId, st);
      } else {
        state.textContent = this._stateLabel(st.state); state.className = "term-state error";
        // an interrupted / failed run that autosaved can be continued
        if (st.state === "interrupted" || st.state === "error") {
          if (st.autosave) this.showResults(jobId, st);
          this._offerResume(jobId, st);
        }
      }
    });
    es.onerror = () => { state.textContent = t("fi.stream_error"); state.className = "term-state error"; es.close(); };
  },
  // ---- autosave / resume (V0.8.2) ----
  _stateLabel(state) {
    const K = { done: "fi.state_done", running: "fi.state_running",
                starting: "fi.state_running", interrupted: "fi.state_interrupted",
                error: "fi.state_error" };
    return K[state] ? t(K[state]) : (state || t("fi.state_ended"));
  },
  _lossTxt(v) {
    return (v != null && isFinite(v)) ? `${t("fi.loss")} ${Number(v).toFixed(2)}` : null;
  },
  // why a model is not valid, from the counts of the full image check
  _checkText(r) {
    return fmt(t("fi.check_" + r.status), r.visible_images, r.expected_images,
               (r.extra_images || []).length);
  },
  // one line of "last autosave · iteration N · loss X · <time>"
  _autosaveTxt(a) {
    if (!a) return "";
    const bits = [];
    if (a.iteration != null) bits.push(fmt(t("fi.autosave_iter"), a.iteration));
    const ls = this._lossTxt(a.loss); if (ls) bits.push(ls);
    if (a.saved_at) bits.push(a.saved_at);
    return t("fi.last_autosave") + " · " + bits.join(" · ");
  },
  async _onAutosave(jobId) {
    if (this._autosaveBusy) return;              // never queue up status fetches
    this._autosaveBusy = true;
    try {
      const st = await api(`/api/run/${jobId}/status`);
      if (!this._termInfo || this._termInfo.jobId !== jobId) return;
      this.showResults(jobId, st);
      const a = st.autosave; const state = $("#term-state");
      if (a && state) {
        const ls = (a.loss != null && isFinite(a.loss)) ? Number(a.loss).toFixed(2) : null;
        state.textContent = ls != null ? fmt(t("fi.state_autosaved"), a.iteration, ls)
                                       : fmt(t("fi.state_autosaved_nl"), a.iteration);
        state.className = "term-state running";
      }
    } catch (e) { /* a transient status read: the next autosave line retries */ }
    finally { this._autosaveBusy = false; }
  },
  // append a "⟲ Resume" button to #term-state when this run can be continued
  async _offerResume(jobId, st) {
    let ok = !!(st && st.autosave);
    if (!ok) {
      try {
        const r = await api("/api/runs/resumable");
        ok = (r.runs || []).some((x) => x.id === jobId && !x.running);
      } catch (e) { ok = false; }
    }
    if (!ok) return;
    if (!this._termInfo || this._termInfo.jobId !== jobId) return;
    const state = $("#term-state"); if (!state || $("#term-resume")) return;
    const b = document.createElement("button");
    b.id = "term-resume"; b.className = "resume-inline";
    b.textContent = t("fi.resume"); b.title = t("fi.resume_hint");
    b.onclick = () => this.doResume(jobId);
    state.appendChild(b);
  },
  async doResume(jobId) {
    const { status, json } = await apiJSONFull(`/api/run/${jobId}/resume`, {});
    if (status >= 200 && status < 300 && json.ok) {
      this.startStream(json.job_id, json.terminal);
      return true;
    }
    const errs = (json.errors && json.errors.length) ? json.errors
                                                     : [json.error || String(status)];
    await modal({ title: t("fi.resume_failed"),
      bodyHTML: `<div class="errlist">${errs.map((e) => "✗ " + esc(e)).join("<br>")}</div>`,
      actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] });
    return false;
  },
  _resumeRow(r) {
    const meta = [r.backend, r.mode, r.optimizer].filter(Boolean).map(esc).join(" · ");
    const files = (r.files || []).map((f) => esc(String(f).split("/").pop())).join(", ");
    const sub = this._autosaveTxt(r.autosave);
    const extra = r.resume_count ? " · " + fmt(t("fi.resumed_n"), r.resume_count) : "";
    const act = r.running
      ? `<span class="resume-running">${t("fi.resume_running")}</span>`
      : `<button class="resume-go" data-id="${esc(r.id)}">${t("fi.resume_action")}</button>`;
    return `<div class="resume-row"><div class="resume-info">` +
      `<div class="resume-id">${esc(r.id)}` +
      `<span class="resume-state ${r.running ? "run" : ""}">${esc(this._stateLabel(r.state))}</span></div>` +
      `<div class="resume-meta">${meta}${files ? " · " + files : ""}${extra}</div>` +
      (sub ? `<div class="resume-sub">${esc(sub)}</div>` : "") +
      `</div><div class="resume-act">${act}</div></div>`;
  },
  async openResumeList() {
    let runs = [];
    try { runs = (await api("/api/runs/resumable")).runs || []; }
    catch (e) {
      return modal({ title: t("fi.resume_failed"),
        bodyHTML: `<div class="errlist">${esc(e.message)}</div>`,
        actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] });
    }
    if (!runs.length) {
      return modal({ title: t("fi.resume_title"),
        bodyHTML: `<div class="resume-empty">${t("fi.resume_none")}</div>`,
        actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] });
    }
    const p = modal({ title: t("fi.resume_title"),
      bodyHTML: `<div class="resume-list">${runs.map((r) => this._resumeRow(r)).join("")}</div>`,
      actions: [{ label: t("common.cancel"), value: null }] });
    // per-row action: close the dialog (via its cancel button), then resume
    $$("#modal-body .resume-go").forEach((b) => b.onclick = () => {
      const id = b.dataset.id, cancel = $("#modal-actions button");
      if (cancel) cancel.click();
      this.doResume(id);
    });
    return p;
  },
  showResults(jobId, st) {
    const area = $("#result-area"); area.innerHTML = "";
    const figs = [];
    const check = st.state === "done" ? st.research : null;
    if (check && (check.valid === false || check.ill_conditioned)) {
      const box = document.createElement("div");
      box.className = "result-notice" + (check.valid ? "" : " bad");
      box.textContent = check.valid
        ? fmt(t("fi.ill"), (check.caustic_arcsec * 1e6).toPrecision(3))
        : fmt(t(st.auto_plan?.task === "verify" ? "fi.failed_check" : "fi.closest"),
              this._checkText(check));
      area.appendChild(box);
    }
    if (st.shape?.plot) figs.push([t("fi.profile_plot"), st.shape.plot]);
    if (st.auto_plan) {
      const links = document.createElement("div"); links.className = "result-links";
      const add = (label, file, open = false) => {
        const a = document.createElement("a");
        a.href = `/api/run/${jobId}/result/${file}`;
        a.textContent = t(label);
        if (open) { a.target = "_blank"; a.rel = "noopener"; a.className = "corner-link"; }
        else a.download = file;
        links.appendChild(a);
      };
      add("fi.plan_file", "auto_plan.json");
      if (st.fitted && Object.keys(st.fitted).length) add("fi.params", "best_params.txt");
      if (st.shape) {
        if (st.shape.corner) {
          add("fi.corner_open", st.shape.corner, true);
          add("fi.corner_file", st.shape.corner);
        }
        add(st.shape.report?.endsWith(".npz") ? "fi.shape_file" : "fi.report", st.shape.report);
        if (st.shape.witness) add("fi.witness", st.shape.witness);
      } else if (st.auto_plan.task === "verify") {
        add("fi.report", "verification.json");
      } else if (st.research && st.state === "done") {
        if (st.research.valid) add("fi.witness", "model_000.dat");
        add("fi.archive", "archive.json");
      }
      area.appendChild(links);
      if (st.shape?.intervals) {
        for (const [label, ranges] of Object.entries(st.shape.intervals)) {
          for (const r of ranges) {
            const row = document.createElement("div");
            row.className = "result-range";
            row.textContent = `${label}  [${Number(r.lower).toPrecision(6)}, ${Number(r.upper).toPrecision(6)}]  ·  ${r.parity}`;
            area.appendChild(row);
          }
        }
      }
    }
    if (st.triptych) figs.push([t("fi.fig_result"), st.triptych]);
    if (st.mcmc && st.mcmc.corner) figs.push([t("fi.fig_corner"), st.mcmc.corner]);
    if (st.mcmc && st.mcmc.trace) figs.push([t("fi.fig_trace"), st.mcmc.trace]);
    if (st.fine_tuning && Array.isArray(st.fine_tuning.stages)) {
      st.fine_tuning.stages.forEach((s) => {
        if (s.triptych && s.dir) figs.push([s.dir, `${s.dir}/${s.triptych}`]);
      });
      // a stage still running shows its last autosave (written into its own dir)
      const fa = st.fine_tuning.autosave;
      if (fa && fa.dir && !fa.complete &&
          !st.fine_tuning.stages.some((s) => s.dir === fa.dir))
        figs.push([`${fa.dir} · ${fmt(t("fi.provisional"), fa.iteration)}`, `${fa.dir}/result.png`]);
    }
    if (!figs.length && !area.childElementCount) { area.classList.add("hidden"); return; }
    // provisional deliverables: written by an autosave while the run continues
    const a = st.autosave, mstep = st.mcmc ? st.mcmc.provisional_step : null;
    if ((a && !a.complete) || mstep != null) {
      const it = (a && a.iteration != null) ? a.iteration : mstep;
      const badge = document.createElement("div");
      badge.className = "result-provisional";
      badge.textContent = fmt(t("fi.provisional"), it);
      area.appendChild(badge);
    }
    figs.forEach(([label, fname]) => {
      const fig = document.createElement("figure"); fig.className = "result-fig";
      fig.innerHTML = `<figcaption>${label}</figcaption>` +
        `<img src="/api/run/${jobId}/result/${fname}?t=${Date.now()}" alt="${label}"/>`;
      area.appendChild(fig);
    });
    area.classList.remove("hidden");
  },
};

// ===================== Editor =====================
const Editor = {
  monacoReady: null, useMonaco: false, mInst: null, mModels: {}, ta: null,
  tabs: [], active: null, changeCb: null, panel: "explorer", clipboard: null,

  init() {
    $$(".icon-btn[data-panel]").forEach((b) => b.onclick = () => this.setPanel(b.dataset.panel));
    $("#icon-settings").onclick = () => Settings.open("unit");
    $("#exp-refresh").onclick = () => this.loadTree();
    $("#exp-new-file").onclick = () => this.newEntry("file", "");
    $("#exp-new-folder").onclick = () => this.newEntry("folder", "");
    $("#btn-save").onclick = () => this.save();
    $("#btn-delete").onclick = () => this.deleteActive();
    this._initResizer();
    this.loadTree(); this.loadTemplates();
    this.renderEmpty();
  },
  setPanel(p) {
    this.panel = p;
    $$(".icon-btn").forEach((b) => b.classList.toggle("active", b.dataset.panel === p));
    $("#explorer-panel").classList.toggle("active", p === "explorer");
    $("#template-panel").classList.toggle("active", p === "template");
  },
  _initResizer() {
    const rz = $("#panel-resizer"), panel = $("#side-panel"); let dragging = false;
    rz.onmousedown = (e) => { dragging = true; e.preventDefault(); document.body.style.cursor = "col-resize"; };
    document.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const w = Math.max(120, Math.min(600, e.clientX - 50));
      panel.style.width = w + "px";
    });
    document.addEventListener("mouseup", () => { dragging = false; document.body.style.cursor = ""; });
  },

  // ---- Monaco / fallback ----
  ensureMonaco() {
    if (this.monacoReady) return this.monacoReady;
    this.monacoReady = new Promise((resolve) => {
      fetch("/static/vendor/monaco/vs/loader.js", { method: "HEAD" }).then((r) => {
        if (!r.ok) throw 0;
        const s = document.createElement("script"); s.src = "/static/vendor/monaco/vs/loader.js";
        s.onload = () => {
          window.require.config({ paths: { vs: "/static/vendor/monaco/vs" } });
          window.require(["vs/editor/editor.main"], () => { this._setupMonaco(); resolve(true); });
        };
        s.onerror = () => { this._setupTextarea(); resolve(false); };
        document.head.appendChild(s);
      }).catch(() => { this._setupTextarea(); resolve(false); });
    });
    return this.monacoReady;
  },
  _setupMonaco() {
    this.useMonaco = true;
    monaco.languages.register({ id: "glade" });
    monaco.languages.setMonarchTokensProvider("glade", {
      tokenizer: {
        root: [
          // a ###### … ###### fence carries a Python cost function -> embedded python
          [/^[ \t]*#{6,}[ \t]*$/, { token: "comment.fence", next: "@lossFence" }],
          [/#.*$/, "comment"],
          [/\$(float|int|str)(\{[^}]*\})?/, "keyword"],
          [/'[^']*'/, "string"], [/"[^"]*"/, "string"],
          [/\{[^}]*\}/, "number.hex"],
          [/[-+]?\d[\d.eE+-]*/, "number"],
          [/[A-Za-z_]\w*/, "identifier"],
        ],
        lossFence: [
          [/^[ \t]*#{6,}[ \t]*$/, { token: "comment.fence", next: "@pop" }],
          [/^(Loss(?:_[123])?)(\s*)(=)/,
            ["keyword", "white",
             { token: "delimiter", next: "@lossPy", nextEmbedded: "python" }]],
          [/#.*$/, "comment"],
          [/./, "identifier"],
        ],
        // Monarch requires the embedded state to carry a nextEmbedded:"@pop" rule
        lossPy: [
          [/^[ \t]*#{6,}[ \t]*$/, { token: "@rematch", next: "@pop", nextEmbedded: "@pop" }],
        ],
      },
    });
    monaco.editor.defineTheme("glade-dark", { base: "vs-dark", inherit: true, rules: [
      { token: "keyword", foreground: "d7ba7d", fontStyle: "bold" },
      { token: "number.hex", foreground: "4ec9b0" } ], colors: {} });
    monaco.editor.defineTheme("glade-light", { base: "vs", inherit: true, rules: [
      { token: "keyword", foreground: "9c6b00", fontStyle: "bold" },
      { token: "number.hex", foreground: "00755f" } ], colors: {} });
  },
  _monacoTheme() { return currentTheme() === "light" ? "glade-light" : "glade-dark"; },
  _setupTextarea() {
    this.useMonaco = false;
    const ta = document.createElement("textarea"); ta.className = "fallback"; ta.spellcheck = false;
    ta.style.display = "none";
    ta.oninput = () => { const t = this._tab(this.active); if (t) { t.content = ta.value; t.dirty = true; this.renderTabs(); this._updateFooter(); } };
    $("#editor-host").appendChild(ta); this.ta = ta;
  },

  // ---- tree rendering ----
  async loadTree() {
    const tree = await api("/api/files/tree");
    const host = $("#file-tree"); host.innerHTML = "";
    host.appendChild(this._renderNode(tree, true));
  },
  _renderNode(node, isRoot) {
    const wrap = document.createElement("div");
    if (node.type === "dir") {
      const row = this._row(node.name, "▶", isRoot ? "🗁" : "🗀", node, "dir");
      const kids = document.createElement("div"); kids.className = "tree-children" + (isRoot ? " open" : "");
      if (isRoot) row.classList.add("open");
      (node.children || []).forEach((c) => kids.appendChild(this._renderNode(c, false)));
      row.onclick = () => { row.classList.toggle("open"); kids.classList.toggle("open"); };
      wrap.appendChild(row); wrap.appendChild(kids);
    } else {
      const row = this._row(node.name, "", "📄", node, "file");
      row.onclick = () => this.openFile(node.path);
      wrap.appendChild(row);
    }
    return wrap;
  },
  _row(label, twisty, ico, node, kind) {
    const row = document.createElement("div"); row.className = "tree-row";
    row.innerHTML = `<span class="twisty">${twisty}</span><span class="ico">${ico}</span><span class="label">${label}</span>`;
    row.oncontextmenu = (e) => { e.preventDefault(); e.stopPropagation(); this._ctx(e, node, kind); };
    return row;
  },
  _ctx(e, node, kind) {
    const items = [];
    if (kind === "dir") {
      items.push({ label: t("ctx.new_file"), action: () => this.newEntry("file", node.path) });
      items.push({ label: t("ctx.new_folder"), action: () => this.newEntry("folder", node.path) });
      if (node.path || this.clipboard) items.push("-");
      if (node.path)
        items.push({ label: t("ctx.copy"), action: () => this.copyEntry(node, kind) });
      if (this.clipboard)
        items.push({ label: t("ctx.paste"), action: () => this.pasteInto(node.path) });
      items.push("-");
      items.push({ label: t("ctx.import"), action: () => this.importFile(node.path) });
      if (node.path) {
        items.push("-");
        items.push({ label: t("ctx.rename"), action: () => this.renameEntry(node) });
        items.push({ label: t("ctx.delete_folder"), action: () => this.deleteEntry(node) });
      }
    } else {
      items.push({ label: t("ctx.open"), action: () => this.openFile(node.path) });
      items.push("-");
      items.push({ label: t("ctx.copy"), action: () => this.copyEntry(node, kind) });
      if (this.clipboard) {
        // paste next to this file, i.e. into its parent folder
        const parent = node.path.includes("/") ? node.path.slice(0, node.path.lastIndexOf("/")) : "";
        items.push({ label: t("ctx.paste"), action: () => this.pasteInto(parent) });
      }
      items.push("-");
      items.push({ label: t("ctx.import"), action: () => this.importFile(node.path) });
      items.push({ label: t("ctx.export"), action: () => this.exportFile(node) });
      items.push({ label: t("ctx.import_clave"), action: () => this.importToClave(node.path) });
      items.push("-");
      items.push({ label: t("ctx.rename"), action: () => this.renameEntry(node) });
      items.push({ label: t("ctx.delete"), action: () => this.deleteEntry(node) });
    }
    ctxMenu(e.clientX, e.clientY, items);
  },
  copyEntry(node, kind) {
    this.clipboard = { path: node.path, name: node.name, type: kind };
  },
  _copyName(base, isFile, attempt) {
    // attempt 0 -> name_copy(.ext), attempt 1 -> name_copy2(.ext), ...
    const suffix = "_copy" + (attempt ? attempt + 1 : "");
    if (isFile && base.includes(".")) {
      const dot = base.lastIndexOf(".");
      return base.slice(0, dot) + suffix + base.slice(dot);
    }
    return base + suffix;
  },
  async pasteInto(dir) {
    const cb = this.clipboard; if (!cb) return;
    let name = cb.name;
    for (let attempt = 0; attempt < 30; attempt++) {
      const dest = dir ? `${dir}/${name}` : name;
      try {
        await apiJSON("/api/files/copy", { path: cb.path, dest });
        await this.loadTree(); FindImage.refresh && FindImage.refresh();
        return;
      } catch (err) {
        if (/exists/i.test(err.message)) {
          name = this._copyName(cb.name, cb.type === "file", attempt);
          continue;
        }
        alert(fmt(t("ed.paste_failed"), err.message)); return;
      }
    }
    alert(fmt(t("ed.paste_failed"), "too many copies"));
  },
  async newEntry(type, dir) {
    const name = await prompt2(type === "folder" ? t("ed.prompt_new_folder") : t("ed.prompt_new_file"),
      type === "file" ? "untitled.dat" : "new_folder");
    if (!name) return;
    const path = dir ? `${dir}/${name}` : name;
    try { await apiJSON("/api/files/create", { path, type }); await this.loadTree();
      if (type === "file") this.openFile(path); }
    catch (e) { alert(e.message); }
  },
  async renameEntry(node) {
    const name = await prompt2(t("ed.prompt_rename"), node.name);
    if (!name || name === node.name) return;
    try { const r = await apiJSON("/api/files/rename", { path: node.path, name }); await this.loadTree();
      const t2 = this._tab(node.path); if (t2) { t2.path = r.path; this.renderTabs(); } }
    catch (e) { alert(e.message); }
  },
  async deleteEntry(node) {
    const ok = await confirm2(t("ed.confirm_delete_title"), fmt(t("ed.confirm_delete"), node.name), true);
    if (!ok) return;
    try { await apiJSON("/api/files/delete", { path: node.path }); this.closeTab(node.path); await this.loadTree(); }
    catch (e) { alert(e.message); }
  },
  async importFile(path) {
    try { const r = await apiJSON("/api/files/import", { path }); await this.loadTree();
      const notes = (r.notes || []).length
        ? `<br>${t("ed.import_notes")}<br><div class="deflist">${r.notes.map(esc).join("<br>")}</div>` : "";
      modal({ title: t("ed.imported"), bodyHTML: `${t("ed.wrote")}<br><div class="deflist">${r.written.join("<br>")}</div>${notes}`,
        actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] }); }
    catch (e) { alert(fmt(t("ed.import_failed"), e.message)); }
  },
  async importToClave(path) {
    try {
      const scene = await apiJSON("/api/files/import_clave", { path });
      // switch to the Clave tab, then hand the scene to the (same-origin) iframe
      $('.navtab[data-page="clave"]').click();
      const frame = $("#clave-frame");
      const send = () => { frame.contentWindow.claveImport(scene); };
      if (frame.contentWindow && frame.contentWindow.claveImport) send();
      else frame.addEventListener("load", send, { once: true });
    } catch (e) { alert(fmt(t("ed.clave_failed"), e.message)); }
  },
  async exportFile(node) {
    const base = await prompt2(t("ed.prompt_export"),
      node.name.replace(/\.[^.]*$/, "") + "_glafic");
    if (!base) return;
    try { const r = await apiJSON("/api/files/export", { files: [node.path], name: base });
      await this.loadTree();
      const note = r.optimize
        ? `<p class="exportnote-ok">${t("ed.export_note_opt")}</p>`
        : `<p class="exportnote-plain">${t("ed.export_note_plain")}</p>`;
      modal({ title: t("ed.exported"), bodyHTML: `${t("ed.wrote")}<br><div class="deflist">${r.written.join("<br>")}</div>${note}`,
        actions: [{ label: t("common.ok"), value: 1, cls: "primary" }] }); }
    catch (e) { alert(fmt(t("ed.export_failed"), e.message)); }
  },

  // ---- templates ----
  async loadTemplates() {
    // fetch the tree for the active units profile (comments switch units)
    const prof = localStorage.getItem(UNITS_PROFILE_KEY) || "default";
    const url = (prof && prof !== "default")
      ? "/api/templates?units=" + encodeURIComponent(prof)
      : "/api/templates";
    const tree = await api(url);
    const host = $("#template-tree"); host.innerHTML = "";
    // arbitrary nesting: a node with `children` is a group; otherwise a leaf.
    tree.forEach((node) => host.appendChild(this._tmplNode(node, 0)));
  },
  _tmplNode(node, depth) {
    const wrap = document.createElement("div");
    const indent = 8 + depth * 14;   // px; matches .tree indentation feel
    if (Array.isArray(node.children)) {
      const open = depth === 0;      // top-level groups open, deeper ones collapsed
      const row = document.createElement("div");
      row.className = "tree-row" + (open ? " open" : "");
      row.style.paddingLeft = indent + "px";
      row.innerHTML = `<span class="twisty">▶</span><span class="ico">▤</span><span class="label">${node.name}</span>`;
      const kids = document.createElement("div");
      kids.className = "tree-children" + (open ? " open" : "");
      node.children.forEach((c) => kids.appendChild(this._tmplNode(c, depth + 1)));
      row.onclick = () => { row.classList.toggle("open"); kids.classList.toggle("open"); };
      wrap.appendChild(row); wrap.appendChild(kids);
    } else {
      const leaf = node;
      const lr = document.createElement("div");
      lr.className = "tree-row" + (leaf.disabled || !leaf.snippet ? " disabled" : "");
      lr.style.paddingLeft = (indent + 16) + "px";
      lr.innerHTML = `<span class="ico">›</span><span class="label">${leaf.name}</span>`;
      if (!leaf.disabled && leaf.snippet) lr.onclick = () => this.insertTemplate(leaf);
      wrap.appendChild(lr);
    }
    return wrap;
  },
  insertTemplate(leaf) {
    if (!this.active) { alert(t("ed.open_first")); return; }
    let text = leaf.snippet;
    if (leaf.key) {
      const doc = this.getValue();
      let maxName = 0; const nre = new RegExp("'" + leaf.key + "(\\d+)'", "g"); let m;
      while ((m = nre.exec(doc))) maxName = Math.max(maxName, +m[1]);
      let maxIdx = 0; const ire = /^\s*'[^']+'\s*:\s*\(\s*(\d+)/gm; let mi;
      while ((mi = ire.exec(doc))) maxIdx = Math.max(maxIdx, +mi[1]);
      text = text.replace("'" + leaf.key + "1'", "'" + leaf.key + (maxName + 1) + "'")
                 .replace(/\(\s*1\s*,/, "(" + (maxIdx + 1) + ",");
    }
    this.insert(text);
  },

  // ---- tabs / files ----
  _tab(path) { return this.tabs.find((t) => t.path === path); },
  async openFile(path) {
    await this.ensureMonaco();
    if (!this._tab(path)) {
      const r = await api("/api/files/read?path=" + encodeURIComponent(path));
      this.tabs.push({ path, content: r.content, dirty: false });
    }
    this.setActive(path);
    this.renderTabs();
  },
  setActive(path) {
    this.active = path; const t = this._tab(path); if (!t) return;
    $(".editor-empty") && $(".editor-empty").remove();
    if (this.useMonaco) {
      if (!this.mModels[path]) {
        this.mModels[path] = monaco.editor.createModel(t.content, "glade");
        this.mModels[path].onDidChangeContent(() => {
          const tab = this._tab(path); if (tab) { tab.content = this.mModels[path].getValue(); tab.dirty = true; this.renderTabs(); this._updateFooter(); }
        });
      }
      if (!this.mInst) {
        this.mInst = monaco.editor.create($("#editor-host"),
          { model: this.mModels[path], theme: this._monacoTheme(), automaticLayout: true,
            fontSize: 13, minimap: { enabled: false }, scrollBeyondLastLine: false });
      } else this.mInst.setModel(this.mModels[path]);
    } else {
      this.ta.style.display = "block"; this.ta.value = t.content;
    }
    this.renderTabs(); this._updateFooter();
  },
  renderEmpty() {
    if (!this.tabs.length) {
      const h = $("#editor-host");
      if (!$(".editor-empty")) { const d = document.createElement("div"); d.className = "editor-empty";
        d.textContent = t("ed.empty_hint"); h.appendChild(d); }
      if (this.ta) this.ta.style.display = "none";
    }
  },
  renderTabs() {
    const bar = $("#tabbar"); bar.innerHTML = "";
    this.tabs.forEach((t) => {
      const name = t.path.slice(t.path.lastIndexOf("/") + 1);
      const tab = document.createElement("div"); tab.className = "tab" + (t.path === this.active ? " active" : "");
      tab.innerHTML = `<span>${t.dirty ? '<span class="dirty">●</span> ' : ""}${name}</span><span class="close">×</span>`;
      tab.querySelector("span").onclick = () => this.setActive(t.path);
      tab.onclick = (e) => { if (!e.target.classList.contains("close")) this.setActive(t.path); };
      tab.querySelector(".close").onclick = (e) => { e.stopPropagation(); this.closeTab(t.path); };
      bar.appendChild(tab);
    });
  },
  closeTab(path) {
    const t2 = this._tab(path); if (!t2) return;
    const doClose = () => {
      this.tabs = this.tabs.filter((x) => x.path !== path);
      if (this.mModels[path]) { this.mModels[path].dispose(); delete this.mModels[path]; }
      if (this.active === path) {
        const next = this.tabs[this.tabs.length - 1];
        if (next) this.setActive(next.path);
        else { this.active = null; if (this.mInst) this.mInst.setModel(null); if (this.ta) this.ta.style.display = "none"; this.renderEmpty(); }
      }
      this.renderTabs(); this._updateFooter();
    };
    if (t2.dirty) confirm2(t("ed.confirm_close_title"), fmt(t("ed.confirm_close"), path), true).then((ok) => ok && doClose());
    else doClose();
  },
  getValue() {
    if (!this.active) return "";
    return this.useMonaco ? this.mModels[this.active].getValue() : this.ta.value;
  },
  insert(text) {
    if (!this.active) return;
    if (this.useMonaco && this.mInst) {
      const sel = this.mInst.getSelection();
      this.mInst.executeEdits("tmpl", [{ range: sel, text, forceMoveMarkers: true }]);
      this.mInst.focus();
    } else if (this.ta) {
      const s = this.ta.selectionStart, e = this.ta.selectionEnd, v = this.ta.value;
      this.ta.value = v.slice(0, s) + text + v.slice(e);
      this.ta.selectionStart = this.ta.selectionEnd = s + text.length;
      const t2 = this._tab(this.active); if (t2) { t2.content = this.ta.value; t2.dirty = true; }
      this.ta.focus();
    }
    this.renderTabs(); this._updateFooter();
  },
  _updateFooter() {
    $("#btn-save").disabled = !this.active;
    $("#btn-delete").disabled = !this.active;
    $("#editor-path").textContent = this.active || "";
  },
  async save() {
    if (!this.active) return;
    const t2 = this._tab(this.active);
    try { await apiJSON("/api/files/write", { path: t2.path, content: this.getValue() });
      t2.content = this.getValue(); t2.dirty = false; this.renderTabs(); this.loadTree(); FindImage.refresh && FindImage.refresh(); }
    catch (e) { alert(fmt(t("ed.save_failed"), e.message)); }
  },
  async deleteActive() {
    if (!this.active) return;
    const ok = await confirm2(t("ed.delete_file_title"), fmt(t("ed.confirm_delete"), this.active), true);
    if (!ok) return;
    try { await apiJSON("/api/files/delete", { path: this.active }); const p = this.active; this.closeTab(p); this.loadTree(); }
    catch (e) { alert(e.message); }
  },
};

// ===================== Unit settings (Editor) =====================
const UNITS_PROFILE_KEY = "glade_units_profile";
// contract-shaped fallback if GET /api/units is unavailable
const UNITS_FALLBACK = {
  categories: {
    mass: { default: "h^-1 Msun", options: ["h^-1 Msun", "Msun"] },
    obs_pos: { default: "mas", options: ["mas", "arcsec"] },
    comp_pos: { default: "arcsec", options: ["arcsec", "mas"] },
    src_pos: { default: "arcsec", options: ["arcsec", "mas"] },
  },
  fixed: { velocity: "km/s", angle: "deg", grid: "arcsec",
           center_offset: "arcsec", time_delay: "days" },
  profiles: [],
};
// the order category rows are shown in
const UNIT_CAT_ORDER = ["obs_pos", "mass", "comp_pos", "src_pos"];

const UnitSetting = {
  data: null, _host: null,
  // kept as a thin alias: anything that still calls UnitSetting.open() lands
  // on the unit page of the Settings dialog
  open() { return Settings.open("unit"); },
  // render the unit page into `container` (called by Settings)
  async mount(container) {
    this._host = container || $("#set-content-unit");
    // fetch the unit universe; fall back to the contract-shaped default
    try { this.data = await api("/api/units"); }
    catch (e) { this.data = UNITS_FALLBACK; }
    if (!this.data || !this.data.categories) this.data = UNITS_FALLBACK;
    const active = localStorage.getItem(UNITS_PROFILE_KEY) || "default";
    this._render(active);
  },
  // re-render in the new language without refetching (language toggle)
  refreshTexts() {
    if (!this.data || !this._host) return;
    const sel = $("#u-profile", this._host);
    this._render(sel ? sel.value : (localStorage.getItem(UNITS_PROFILE_KEY) || "default"));
  },
  _profileUnits(name) {
    // units map for a named profile ('default' -> {} = each category's default)
    if (!name || name === "default") return {};
    const p = (this.data.profiles || []).find((x) => x.name === name);
    return (p && p.units) || {};
  },
  _catOrder() {
    const cats = this.data.categories || {};
    const ordered = UNIT_CAT_ORDER.filter((k) => k in cats);
    Object.keys(cats).forEach((k) => { if (!ordered.includes(k)) ordered.push(k); });
    return ordered;
  },
  _render(profileName) {
    const cats = this.data.categories || {};
    const fixed = this.data.fixed || {};
    const cur = this._profileUnits(profileName);
    const names = ["default", ...((this.data.profiles || []).map((p) => p.name))];
    const profOpts = names.map((n) =>
      `<option value="${esc(n)}"${n === profileName ? " selected" : ""}>${esc(n)}</option>`).join("");
    // adjustable category rows
    const catRows = this._catOrder().map((k) => {
      const c = cats[k];
      const chosen = cur[k] || c.default;
      const opts = (c.options || [c.default]).map((o) =>
        `<option value="${esc(o)}"${o === chosen ? " selected" : ""}>${esc(o)}</option>`).join("");
      return `<tr><td class="ut-label">${t("unit.cat." + k)}</td>` +
        `<td><select class="ut-select" data-cat="${esc(k)}">${opts}</select></td></tr>`;
    }).join("");
    // fixed (read-only) rows
    const fixedRows = Object.entries(fixed).map(([k, v]) =>
      `<tr class="ut-fixed"><td class="ut-label">${t("unit.fixed." + k)}</td>` +
      `<td><span class="ut-fixedval">${esc(v)}</span></td></tr>`).join("");

    const body =
      `<div class="unit-toprow">` +
        `<label class="unit-field"><span>${t("unit.profile")}</span>` +
          `<select id="u-profile">${profOpts}</select></label>` +
        `<label class="unit-field"><span>${t("unit.save_as")}</span>` +
          `<input id="u-name" value="${profileName === "default" ? "" : esc(profileName)}" placeholder="${esc(t("unit.new_profile"))}" /></label>` +
      `</div>` +
      `<table class="unit-table"><thead><tr>` +
        `<th>${t("unit.col_category")}</th><th>${t("unit.col_unit")}</th></tr></thead>` +
        `<tbody>${catRows}</tbody></table>` +
      `<div class="unit-fixed-note">${t("unit.fixed_note")}</div>` +
      `<table class="unit-table unit-table-fixed"><tbody>${fixedRows}</tbody></table>` +
      `<div class="unit-custom-note">${t("unit.custom_note")}</div>`;

    const host = this._host || $("#set-content-unit");
    host.innerHTML = body;
    // switching the profile selector reloads that profile's values + name
    $("#u-profile", host).onchange = (e) => this._render(e.target.value);
  },
  // POST the profile, remember it, refresh the templates. -> Promise<boolean>
  async save() {
    const host = this._host || $("#set-content-unit");
    const nameInput = $("#u-name", host), profSel = $("#u-profile", host);
    if (!nameInput || !profSel) return true;            // nothing rendered yet
    const name = (nameInput.value || "").trim() || profSel.value || "default";
    const units = {};
    $$(".ut-select", host).forEach((sel) => { units[sel.dataset.cat] = sel.value; });
    if (name !== "default") {
      try { await apiJSON("/api/units/save", { name, units }); }
      catch (e) { alert(fmt(t("unit.save_failed"), e.message)); return false; }
      // reflect the saved profile locally so a reopen shows it
      const list = (this.data.profiles = this.data.profiles || []);
      const ex = list.find((p) => p.name === name);
      if (ex) ex.units = units; else list.push({ name, units });
    }
    localStorage.setItem(UNITS_PROFILE_KEY, name);
    // re-fetch templates so snippet comments switch to the chosen units
    try { await Editor.loadTemplates(); } catch (e) { /* editor may not be mounted */ }
    return true;
  },
};

// ===================== Cost function (Settings page 2) =====================
const COSTFN_TARGETS = ["Loss", "Loss_1", "Loss_2", "Loss_3"];
const COSTFN_FENCE_RE = /^[ \t]*#{6,}[ \t]*$/;
const COSTFN_TARGET_RE = /^(Loss(?:_[123])?)\s*=/;
const COSTFN_BLANK = {
  point: "Loss = chi2_pos + chi2_mag\n",
  extend: "Loss = pos + flux + td + pixel + prior_pt + prior_ext + prior_lens + penalty\n",
};
// completion items are read live by the single provider registered below
let CF_VARS = [];
let CF_COMPLETION_REGISTERED = false;
function cfRegisterCompletion() {
  if (CF_COMPLETION_REGISTERED || !window.monaco) return;
  CF_COMPLETION_REGISTERED = true;
  monaco.languages.registerCompletionItemProvider("python", {
    provideCompletionItems(model, position) {
      const word = model.getWordUntilPosition(position);
      const range = {
        startLineNumber: position.lineNumber, endLineNumber: position.lineNumber,
        startColumn: word.startColumn, endColumn: word.endColumn,
      };
      return {
        suggestions: (CF_VARS || []).map((v) => ({
          label: v.name,
          kind: monaco.languages.CompletionItemKind.Variable,
          insertText: v.name,
          detail: v.doc || "",
          documentation: v.doc || "",
          range,
        })),
      };
    },
  });
}

const CostFn = {
  mode: "point", nImg: 0, header: "",
  presets: [], active: { point: null, extend: null },
  targets: COSTFN_TARGETS.slice(), fileBlocks: {}, target: "Loss",
  loaded: "",                                   // last text loaded/saved (dirty check)
  mono: false, hdrEd: null, bodyEd: null, hdrTa: null, bodyTa: null,
  _wired: false,

  // ---------- lifecycle ----------
  async show() {
    this._wire();
    await this._ensureEditors();
    this._layout();
    await this.load();
  },
  _wire() {
    if (this._wired) return;
    this._wired = true;
    $("#cf-target").onchange = (e) => { this.target = e.target.value; this.clearError(); this.applyTarget(); };
    $("#cf-new").onclick = () => this.newPreset();
    $("#cf-restore").onclick = () => this.restore();
  },
  async _ensureEditors() {
    if (this.hdrEd || this.hdrTa) return;        // created once, kept for the page lifetime
    const useM = await Editor.ensureMonaco();
    const hHost = $("#cf-header"), bHost = $("#cf-editor");
    if (useM && window.monaco) {
      this.mono = true;
      this.hdrEd = monaco.editor.create(hHost, {
        value: "", language: "python", theme: Editor._monacoTheme(),
        readOnly: true, readOnlyMessage: { value: "" },
        lineNumbers: "off", minimap: { enabled: false }, scrollBeyondLastLine: false,
        fontSize: 12, renderLineHighlight: "none", folding: false, wordWrap: "on",
        fixedOverflowWidgets: true, automaticLayout: true,
      });
      this.bodyEd = monaco.editor.create(bHost, {
        value: "", language: "python", theme: Editor._monacoTheme(),
        fontSize: 13, minimap: { enabled: false }, scrollBeyondLastLine: false,
        fixedOverflowWidgets: true, automaticLayout: true,
        tabSize: 4, insertSpaces: true,
      });
      cfRegisterCompletion();
    } else {
      this.mono = false;
      const h = document.createElement("textarea");
      h.readOnly = true; h.spellcheck = false; hHost.appendChild(h); this.hdrTa = h;
      const b = document.createElement("textarea");
      b.spellcheck = false; bHost.appendChild(b); this.bodyTa = b;
    }
  },
  _layout() {
    if (this.hdrEd) this.hdrEd.layout();
    if (this.bodyEd) this.bodyEd.layout();
  },

  // ---------- text accessors (work on plain text in both modes) ----------
  getBody() {
    if (this.mono) return this.bodyEd ? this.bodyEd.getValue() : "";
    return this.bodyTa ? this.bodyTa.value : "";
  },
  setBody(text) {
    const txt = text == null ? "" : String(text);
    if (this.mono && this.bodyEd) this.bodyEd.setValue(txt);
    else if (this.bodyTa) this.bodyTa.value = txt;
    this.loaded = txt;
    this._clearMarkers();
  },
  setHeader(text) {
    const txt = text == null ? "" : String(text);
    if (this.mono && this.hdrEd) this.hdrEd.setValue(txt);
    else if (this.hdrTa) this.hdrTa.value = txt;
  },

  // ---------- server ----------
  _query() {
    const path = Editor.active || "";
    const parts = [];
    // the server infers the mode from the file, so `mode` is only sent without one
    if (!path) parts.push("mode=point");
    parts.push("path=" + encodeURIComponent(path));
    parts.push("lang=" + encodeURIComponent(LANG));
    return "/api/costfn?" + parts.join("&");
  },
  async load() {
    let d;
    try { d = await api(this._query()); }
    catch (e) { this.showError(e.message); return; }
    this._absorbAll(d);
    this.setHeader(this.header);
    this._renderTargets();
    this._renderMeta();
    this.renderPresets();
    this.applyTarget();
  },
  _absorbAll(d) {
    if (!d) return;
    this.mode = d.mode === "extend" ? "extend" : "point";
    this.nImg = +d.n_img || 0;
    this.header = d.header || "";
    this.presets = Array.isArray(d.presets) ? d.presets : [];
    this.active = d.active || { point: null, extend: null };
    this.targets = (Array.isArray(d.targets) && d.targets.length) ? d.targets : COSTFN_TARGETS.slice();
    this.fileBlocks = d.file_blocks || {};
    CF_VARS = Array.isArray(d.variables) ? d.variables : [];
  },
  // presets/active coming back from save/delete/restore
  _absorb(r) {
    if (!r) return;
    if (Array.isArray(r.presets)) this.presets = r.presets;
    if (r.active) this.active = r.active;
    this.renderPresets();
  },

  // ---------- rendering ----------
  _renderTargets() {
    const sel = $("#cf-target");
    const cur = this.targets.indexOf(this.target) >= 0 ? this.target : this.targets[0];
    this.target = cur;
    sel.innerHTML = this.targets.map((x) =>
      `<option value="${esc(x)}"${x === cur ? " selected" : ""}>${esc(x)}</option>`).join("");
    sel.title = t("set.target_tip");
  },
  _renderMeta() {
    $("#cf-mode").textContent = this.mode;
    $("#cf-nimg").textContent = "n_img " + this.nImg;
    const f = $("#cf-file");
    f.textContent = Editor.active || t("set.nofile");
    f.title = f.textContent;
    $("#cf-target").title = t("set.target_tip");
  },
  renderPresets() {
    const host = $("#cf-preset-list");
    if (!host) return;
    const act = this.active ? this.active[this.mode] : null;
    const rows = this.presets.filter((p) => p && p.mode === this.mode);
    if (!rows.length) {
      host.innerHTML = `<div class="cf-empty">—</div>`;
      return;
    }
    host.innerHTML = rows.map((p, i) => {
      const tags =
        (p.builtin ? `<span class="cf-tag">${esc(t("set.builtin"))}</span>` : "") +
        (p.name === act ? `<span class="cf-tag active-tag">● ${esc(t("set.active"))}</span>` : "");
      return `<div class="cf-preset${p.name === act ? " active" : ""}" data-i="${i}" ` +
        `title="${esc(p.description || p.name)}">` +
        `<span class="cf-pname">${esc(p.name)}</span>${tags}` +
        `<button class="cf-del" data-i="${i}" title="${esc(t("common.delete"))}">🗑</button></div>`;
    }).join("");
    $$(".cf-preset", host).forEach((el) => {
      el.onclick = (ev) => {
        if (ev.target && ev.target.classList.contains("cf-del")) return;
        this.loadPreset(rows[+el.dataset.i]);
      };
    });
    $$(".cf-del", host).forEach((b) => {
      b.onclick = (ev) => { ev.stopPropagation(); this.del(rows[+b.dataset.i]); };
    });
  },
  // language toggle: refetch the (localised) header, redraw the chrome
  async refreshTexts() {
    this._renderMeta();
    this.renderPresets();
    if (!this.hdrEd && !this.hdrTa) return;
    try {
      const d = await api(this._query());
      if (d) {
        this.header = d.header || this.header;
        if (Array.isArray(d.variables)) CF_VARS = d.variables;
        this.setHeader(this.header);
      }
    } catch (e) { /* keep the previous header */ }
  },

  // ---------- preset actions ----------
  _blank() { return COSTFN_BLANK[this.mode] || COSTFN_BLANK.point; },
  applyTarget() {
    const fb = this.fileBlocks ? this.fileBlocks[this.target] : null;
    if (fb && typeof fb.code === "string") {
      // the open .dat already carries a block for this target -> show that
      $("#cf-name").value = "";
      this.setBody(fb.code);
    } else {
      const act = this.active ? this.active[this.mode] : null;
      const p = this.presets.find((x) => x && x.mode === this.mode && x.name === act);
      $("#cf-name").value = p ? p.name : "";
      this.setBody(p ? (p.code || "") : this._blank());
    }
    this.renderPresets();
  },
  async loadPreset(p) {
    if (!p) return;
    if (this.getBody() !== this.loaded) {
      const ok = await confirm2(t("set.title"), esc(t("set.discard_confirm")));
      if (!ok) return;
    }
    $("#cf-name").value = p.name || "";
    this.setBody(p.code || "");
    this.clearError();
    this.renderPresets();
  },
  newPreset() {
    $("#cf-name").value = "";
    this.setBody(this._blank());
    this.clearError();
    this.renderPresets();
  },
  async del(p) {
    if (!p) return;
    const ok = await confirm2(t("common.delete"),
      fmt(t("set.delete_confirm"), "<b>" + esc(p.name) + "</b>"), true);
    if (!ok) return;
    try { this._absorb(await apiJSON("/api/costfn/delete", { name: p.name })); }
    catch (e) { this.showError(e.message); }
  },
  async restore() {
    const ok = await confirm2(t("set.restore"), esc(t("set.restore_confirm")));
    if (!ok) return;
    try { this._absorb(await apiJSON("/api/costfn/restore", {})); }
    catch (e) { this.showError(e.message); }
  },

  // ---------- validate / save ----------
  async validate() {
    this.clearError();
    let r;
    try {
      r = await apiJSONFull("/api/costfn/validate",
        { code: this.getBody(), mode: this.mode, n_img: this.nImg, path: Editor.active || "" });
    } catch (e) { this.showError(e.message); return; }
    const j = r.json || {};
    if (r.status >= 200 && r.status < 300 && j.ok) this.showOk(fmt(t("set.ok_value"), String(j.value)));
    else this.showError(j.error || ("HTTP " + r.status), j.line);
  },
  async save() {
    const name = ($("#cf-name").value || "").trim();
    if (!name) { this.showError(t("set.name_required")); return; }
    const code = this.getBody();
    let r;
    try {
      r = await apiJSONFull("/api/costfn/save",
        { name, code, mode: this.mode, activate: true, target: this.target, path: Editor.active || "" });
    } catch (e) { this.showError(e.message); return; }
    const j = r.json || {};
    if (r.status < 200 || r.status >= 300 || !j.ok) {
      this.showError(j.error || ("HTTP " + r.status), j.line);
      return;
    }
    this._absorb(j);
    this.loaded = code;
    if (!Editor.active) { this.showOk(t("set.saved_nofile")); return; }
    this.insertBlock(j.block || "");
    Settings.close();
  },

  // ---------- fenced-block insertion into the open .dat ----------
  // returns {start, end} 0-based line indices of the fences, or null
  _findBlock(lines, target) {
    for (let i = 0; i < lines.length; i++) {
      if (!COSTFN_FENCE_RE.test(lines[i])) continue;
      let j = i + 1, tgt = null;
      for (; j < lines.length; j++) {
        if (COSTFN_FENCE_RE.test(lines[j])) break;
        if (tgt === null) { const m = lines[j].match(COSTFN_TARGET_RE); if (m) tgt = m[1]; }
      }
      if (j >= lines.length) return null;          // unterminated fence -> ignore
      if (tgt === target) return { start: i, end: j };
      i = j;                                       // continue after the closing fence
    }
    return null;
  },
  insertBlock(block) {
    if (!Editor.active || !block) return false;
    const text = Editor.getValue();
    const lines = text.split(/\r?\n/);
    const hit = this._findBlock(lines, this.target);
    const model = Editor.useMonaco ? Editor.mModels[Editor.active] : null;
    if (model && Editor.mInst) {
      let range, txt;
      if (hit) {
        const endLine = hit.end + 1;               // 1-based closing fence line
        if (endLine < model.getLineCount()) {
          range = { startLineNumber: hit.start + 1, startColumn: 1,
                    endLineNumber: endLine + 1, endColumn: 1 };
          txt = block;                             // block already ends with "\n"
        } else {
          range = { startLineNumber: hit.start + 1, startColumn: 1,
                    endLineNumber: endLine, endColumn: model.getLineMaxColumn(endLine) };
          txt = block.replace(/\n$/, "");
        }
      } else {
        const full = model.getFullModelRange();
        range = { startLineNumber: full.endLineNumber, startColumn: full.endColumn,
                  endLineNumber: full.endLineNumber, endColumn: full.endColumn };
        txt = (text.length ? (text.endsWith("\n") ? "\n" : "\n\n") : "") + block;
      }
      // executeEdits keeps undo history and fires the tab's dirty listener
      Editor.mInst.executeEdits("costfn", [{ range, text: txt, forceMoveMarkers: true }]);
    } else if (Editor.ta) {
      let out;
      if (hit) {
        const rep = block.replace(/\n$/, "").split("\n");
        lines.splice(hit.start, hit.end - hit.start + 1, ...rep);
        out = lines.join("\n");
      } else {
        out = text + (text.length ? (text.endsWith("\n") ? "\n" : "\n\n") : "") + block;
      }
      Editor.ta.value = out;
      const tab = Editor._tab(Editor.active);
      if (tab) { tab.content = out; tab.dirty = true; }
      Editor.renderTabs(); Editor._updateFooter();
    }
    return true;
  },

  // ---------- error line + markers ----------
  showOk(msg) {
    const el = $("#cf-error");
    el.textContent = String(msg == null ? "" : msg);
    el.classList.remove("hidden", "err"); el.classList.add("ok");
    this._clearMarkers();
  },
  showError(msg, line) {
    const el = $("#cf-error");
    el.textContent = String(msg == null ? "" : msg);
    el.classList.remove("hidden", "ok"); el.classList.add("err");
    this._marker(msg, line);
  },
  clearError() {
    const el = $("#cf-error");
    el.textContent = ""; el.classList.remove("ok", "err"); el.classList.add("hidden");
    this._clearMarkers();
  },
  _model() { return (this.mono && this.bodyEd) ? this.bodyEd.getModel() : null; },
  _marker(msg, line) {
    const m = this._model();
    if (!m || !window.monaco) return;
    if (!line || line < 1) { monaco.editor.setModelMarkers(m, "costfn", []); return; }
    const ln = Math.max(1, Math.min(line, m.getLineCount()));
    monaco.editor.setModelMarkers(m, "costfn", [{
      severity: monaco.MarkerSeverity.Error,
      message: String(msg == null ? "" : msg),
      startLineNumber: ln, startColumn: 1,
      endLineNumber: ln, endColumn: m.getLineMaxColumn(ln),
    }]);
  },
  _clearMarkers() {
    const m = this._model();
    if (m && window.monaco) monaco.editor.setModelMarkers(m, "costfn", []);
  },
};

// ===================== Settings dialog geometry =====================
// Every pane of the dialog is drag-resizable and the sizes survive a reload:
//   * a column splitter moves width between its two neighbours only, so the
//     dialog itself keeps its size;
//   * the two dialog edges resize the dialog.  It stays centred, so a delta of
//     dx has to widen it by 2*dx for the dragged edge to track the cursor;
//   * the splitter under the code editor grows the editor and, with it, the
//     dialog height (the editor is the flex:1 pane, so it absorbs the change).
// Double-clicking any handle restores the factory sizes.
const SettingsResize = {
  KEY: "glade_set_dims",
  DEF: { nav: 300, mid: 600, side: 300, h: 640, hdr: 150 },
  MIN: { nav: 140, mid: 320, side: 150, h: 400, hdr: 40 },
  SPLIT: 5,            // .set-split flex-basis  |  keep in sync with style.css
  BORDER: 2,           // .settings-dlg left + right border (box-sizing: border-box)
  d: null, _wired: false,

  dims() {
    if (this.d) return this.d;
    const d = Object.assign({}, this.DEF);
    d.h = Math.min(d.h, Math.round(innerHeight * 0.88));
    try {
      const raw = JSON.parse(localStorage.getItem(this.KEY) || "null");
      if (raw && typeof raw === "object") {
        for (const k of Object.keys(this.DEF))
          if (Number.isFinite(raw[k])) d[k] = raw[k];
      }
    } catch (e) { /* corrupt entry: keep the factory sizes */ }
    this.d = d;
    return d;
  },
  _store() { try { localStorage.setItem(this.KEY, JSON.stringify(this.d)); } catch (e) {} },
  reset() {
    this.d = null;
    try { localStorage.removeItem(this.KEY); } catch (e) {}
    this.apply();
  },

  _wide() { return Settings.page === "costfn"; },
  // width the dialog spends on things that are not a column
  _chrome() { return this.BORDER + this.SPLIT + (this._wide() ? this.SPLIT : 0); },
  _maxW() { return Math.max(420, innerWidth * 0.96) - this._chrome(); },
  // how wide one column may get before the dialog no longer fits the viewport
  _maxCol(key) {
    const d = this.d, wide = this._wide();
    const others = (key === "nav" ? 0 : d.nav) + (key === "mid" ? 0 : d.mid)
                 + (wide && key !== "side" ? d.side : 0);
    return Math.max(this.MIN[key], this._maxW() - others);
  },

  _clamp() {
    const d = this.d, m = this.MIN, wide = this._wide();
    for (const k of ["nav", "mid", "side", "hdr"]) d[k] = Math.max(m[k], d[k]);
    let over = d.nav + d.mid + (wide ? d.side : 0) - this._maxW();
    for (const k of ["mid", "side", "nav"]) {          // give the middle back first
      if (over <= 0) break;
      if (k === "side" && !wide) continue;
      const give = Math.min(over, d[k] - m[k]);
      d[k] -= give; over -= give;
    }
    d.h = Math.max(m.h, Math.min(d.h, innerHeight * 0.94));
    d.hdr = Math.min(d.hdr, Math.max(m.hdr, d.h - 330));   // never squeeze the editor out
  },

  apply() {
    const dlg = $(".settings-dlg");
    if (!dlg) return;
    const d = this.dims();
    this._clamp();
    const w = d.nav + d.mid + (this._wide() ? d.side : 0) + this._chrome();
    dlg.style.setProperty("--set-nav-w", d.nav + "px");
    dlg.style.setProperty("--set-mid-w", d.mid + "px");
    dlg.style.setProperty("--set-side-w", d.side + "px");
    dlg.style.setProperty("--set-hdr-h", d.hdr + "px");
    dlg.style.setProperty("--set-w", Math.round(w) + "px");
    dlg.style.setProperty("--set-h", Math.round(d.h) + "px");
    if (Settings.page === "costfn") CostFn._layout();
  },

  _drag(e, axis, onMove, sign = 1) {
    if (e.button !== 0) return;
    e.preventDefault();
    const el = e.currentTarget;
    const start = axis === "x" ? e.clientX : e.clientY;
    const snap = Object.assign({}, this.dims());
    const cls = axis === "x" ? "set-resizing-col" : "set-resizing-row";
    el.classList.add("dragging");
    document.body.classList.add(cls);
    const move = (ev) => {
      onMove(sign * ((axis === "x" ? ev.clientX : ev.clientY) - start), snap);
      this.apply();
    };
    const up = () => {
      document.removeEventListener("mousemove", move);
      document.removeEventListener("mouseup", up);
      el.classList.remove("dragging");
      document.body.classList.remove(cls);
      this._store();
    };
    document.addEventListener("mousemove", move);
    document.addEventListener("mouseup", up);
  },

  wire() {
    if (this._wired) return;
    this._wired = true;
    const MIN = this.MIN;
    // a splitter: width leaves one column and enters the other, total unchanged
    const swap = (grow, shrink) => (dx, s) => {
      const k = Math.min(Math.max(dx, MIN[grow] - s[grow]), s[shrink] - MIN[shrink]);
      this.d[grow] = s[grow] + k;
      this.d[shrink] = s[shrink] - k;
    };
    $("#set-split-nav").onmousedown = (e) => this._drag(e, "x", swap("nav", "mid"));
    $("#set-split-side").onmousedown = (e) => this._drag(e, "x", swap("mid", "side"));
    // a dialog edge: the whole dialog grows, so stop at the viewport instead of
    // letting _clamp() take the difference out of a column the user is not dragging
    const edge = (pick) => (dx, s) => {
      const k = pick();
      this.d[k] = Math.min(this._maxCol(k), Math.max(MIN[k], s[k] + 2 * dx));
    };
    $(".set-grip-left").onmousedown = (e) =>
      this._drag(e, "x", edge(() => "nav"), -1);
    $(".set-grip-right").onmousedown = (e) =>
      this._drag(e, "x", edge(() => (this._wide() ? "side" : "mid")));
    $$("#settings-modal .cf-hsplit").forEach((el) => {
      el.onmousedown = (e) => this._drag(e, "y", (dy, s) => {
        if (el.dataset.hgrip === "dlg") this.d.h = s.h + 2 * dy;
        else this.d.hdr = s.hdr + dy;
      });
    });
    $$("#settings-modal .set-split, #settings-modal .set-grip, #settings-modal .cf-hsplit")
      .forEach((el) => { el.ondblclick = () => this.reset(); });
    addEventListener("resize", () => { if (Settings.isOpen()) this.apply(); });
  },
};

// ===================== Settings dialog (Editor rail) =====================
const Settings = {
  page: "unit", _wired: false,
  isOpen() { const b = $("#settings-modal"); return !!b && !b.classList.contains("hidden"); },
  _wire() {
    if (this._wired) return;
    this._wired = true;
    $("#set-close").onclick = () => this.close();
    SettingsResize.wire();
    $$("#settings-modal .set-nav-item").forEach((it) => {
      // re-clicking the current row would reload the page and drop unsaved edits
      it.onclick = () => { if (it.dataset.page !== this.page) this.selectPage(it.dataset.page); };
    });
    // ESC closes — unless the focus is inside a Monaco editor (it owns that key)
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !this.isOpen()) return;
      const ae = document.activeElement;
      if (ae && ae.closest && ae.closest(".monaco-editor")) return;
      this.close();
    });
    // a click on the backdrop does nothing on purpose
  },
  async open(page) {
    this._wire();
    $("#settings-modal").classList.remove("hidden");
    $("#icon-settings").classList.add("active");
    await this.selectPage(page || this.page || "unit");
  },
  close() {
    $("#settings-modal").classList.add("hidden");
    $("#icon-settings").classList.remove("active");
    Editor.setPanel(Editor.panel);                 // restore the rail highlight
    if (Editor.active) {
      if (Editor.useMonaco && Editor.mInst) Editor.mInst.focus();
      else if (Editor.ta) Editor.ta.focus();
    }
  },
  async selectPage(page) {
    this.page = page === "costfn" ? "costfn" : "unit";
    const costfn = this.page === "costfn";
    $$("#settings-modal .set-nav-item").forEach((it) =>
      it.classList.toggle("active", it.dataset.page === this.page));
    $("#set-content-unit").classList.toggle("hidden", costfn);
    $("#set-content-costfn").classList.toggle("hidden", !costfn);
    $("#set-split-side").classList.toggle("hidden", !costfn);
    $("#set-side-costfn").classList.toggle("hidden", !costfn);
    SettingsResize.apply();                        // the side list changes the width
    this._renderActions();
    if (costfn) await CostFn.show();
    else await UnitSetting.mount($("#set-content-unit"));
  },
  _renderActions() {
    const ad = $("#settings-actions");
    ad.innerHTML = "";
    const cancel = document.createElement("button");
    cancel.textContent = t("common.cancel");
    cancel.onclick = () => this.close();
    ad.appendChild(cancel);
    const right = document.createElement("div");
    right.className = "set-act-right";
    if (this.page === "costfn") {
      const val = document.createElement("button");
      val.textContent = t("set.validate");
      val.onclick = () => CostFn.validate();
      right.appendChild(val);
    }
    const save = document.createElement("button");
    save.textContent = t("common.save"); save.className = "primary";
    save.onclick = () => (this.page === "costfn" ? CostFn.save() : this._saveUnit());
    right.appendChild(save);
    ad.appendChild(right);
  },
  async _saveUnit() {
    const ok = await UnitSetting.save();
    if (ok) this.close();
  },
  // called from applyLang() when the language toggles
  refreshTexts() {
    if (!this.isOpen()) return;
    this._renderActions();
    if (this.page === "costfn") CostFn.refreshTexts();
    else UnitSetting.refreshTexts();
  },
};

// ===================== boot =====================
$("#btn-lang").onclick = () => {
  LANG = LANG === "en" ? "zh" : "en";
  localStorage.setItem("glade_lang", LANG);
  applyLang();
  Clave.syncLang();
};
$("#btn-theme").onclick = () => {
  applyTheme(currentTheme() === "dark" ? "light" : "dark");
};
applyTheme(currentTheme());
applyLang();
FindImage.init();
Editor.init();
