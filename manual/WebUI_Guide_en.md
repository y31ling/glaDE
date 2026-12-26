# GLADE WebUI guide

[FindImage](#1-findimage) runs jobs and shows results · [Editor](#2-editor) manages inputs, units and loss functions · [Clave](#3-clave) lets you move sources and lenses

Run `./run_webui.sh` from the GLADE root. Open <http://localhost:6017>. Switch language or theme at the top right. [Installation](GLADE_Manual_en.md#2-installation-update-and-uninstallation) · [中文](WebUI_Guide_zh.md)

## 1 FindImage

![Backend, file list, run controls and terminal with results](assets/webui_result_en.webp)

### ① Run settings

Click the fan to switch between **Auto** and **Manual**. **Auto FIT** is the default. Select files to preview the device, method, population and grid. **Save** returns to the terminal. The browser remembers your choices. [Algorithms chosen by Auto](GLADE_Manual_en.md#45j-auto-hybrid-substructure)

![Task selection and Auto FIT run preview](assets/webui_auto_en.webp)

- **Auto FIT** minimizes Loss and scans movable subhalos. Fixed models switch to **VERIFY**.
- **REFINE** improves an existing fit. Select the original input, then load a fixed `.dat`, best parameters or JSON, or use the last result. Optional center limits use mas.
- **SHAPE** (in development) opens a corner map or scans one or two axes. **Open saved SHAPE** reads NPZ and older JSON files. **FEASIBILITY** stops at the first match, by default q ≤ 3.
- **Manual** offers [CPU or GPU](GLADE_Manual_en.md#45f-cpu-or-gpu), Calcimage, Optimize and MCMC-only. Methods include DE, BIPOP-CMA-ES, jSO, Hybrid, Substructure and CPU-only [amoeba](GLADE_Manual_en.md#45b-amoeba). For sampling after a fit, set [`MCMC_ENABLED = True`](GLADE_Manual_en.md#45g-mcmc).

### ② File list

This shows `InputFiles/`. If empty, create a file in **Editor** or copy one into the directory and click **⟳**.

GLADE [merges checked files](GLADE_Manual_en.md#48g-multiple-files) into **one job** in selection order. Define each variable once. You can select a [glafic `.input`](GLADE_Manual_en.md#47-glafic-compatibility) directly. Leave its observation and prior files unchecked in the same folder. With amoeba, run `.input` and `.dat` separately.

### ③ Run controls

- **Run** starts a new job. Check the filenames beside the button and review any defaults before clicking **Confirm**. Fix configuration errors in Editor and save.
- **Resume…** lists unfinished jobs with [checkpoints](GLADE_Manual_en.md#45a-general). Click **Resume** beside the ID to reuse the original inputs, backend and output directory. Start a new job if the data, bounds or loss changed.

### ④ Terminal and results

The title bar shows the job ID and status. **Provisional** plots can change. Once **done**, check position residuals, magnifications and the image plane for a point-source fit. A notice above the results means that no valid model was found and the closest candidate is shown, or that the solution is [ill-conditioned](GLADE_Manual_en.md#output-directory). MCMC adds corner and trace plots.

Download the plan, parameters and model from the results. [`runs/<job_id>/`](GLADE_Manual_en.md#output-directory) holds `job.log` and `best_params.txt`. SHAPE saves `shape.npz` and an offline HTML map when feasible models are found.

## 2 Editor

The left icons open **Explorer**, **Templates** and **Settings**, from top to bottom. The active file appears on the right.

![Three Editor sidebar icons, the file context menu and the editing area](assets/webui_edit_en.webp)

### ① Explorer

Click to open files. Use **＋** for a file, the folder icon for a directory and **⟳** to refresh. Right-click a folder to create files inside it.

Right-click a file to copy, paste, rename or delete it. These three menu actions read the **single saved file** you clicked.

| Menu action | What it does |
|---|---|
| Import glafic → glade | Converts an `.input` into model and observation files. Check the dialog for items that did not transfer. |
| Export glade → glafic | Writes an `.input` and companion files. Free parameters trigger an optimization setup. [Conversion rules](GLADE_Manual_en.md#47-glafic-compatibility) |
| Import to Clave | Replaces the scene with the sources and lenses in the file. Ranges collapse to representative values. |

### ② Templates

Click to insert a snippet at the cursor or replace the selection. Fill in [placeholders](GLADE_Manual_en.md#48f-other-syntax) such as `$float` and `$int`.

![Template groups and the Images Data snippet inserted in the editor](assets/webui_snippets_en.webp)

| Group | What it inserts |
|---|---|
| OBS DATA | [Images Data](GLADE_Manual_en.md#43-image-data) for a point source and observations, [Constants](GLADE_Manual_en.md#42-constants) for cosmology and grid, Extend_images for extended images. |
| Source | A point source on its own. Images Data already includes one. |
| Lens / Sub-structure | A main lens or substructure. [Parameter order by model](GLADE_Manual_en.md#44-lens) |
| Extend Source | An extended-source brightness profile. |
| Algorithm parameters | [Optimizer](GLADE_Manual_en.md#45-optimization), staged fitting or plot settings. Optimizer snippets include a loss block. |
| MCMC | [Sampling settings](GLADE_Manual_en.md#45g-mcmc). |

### ③ Settings

#### Unit Setting

Choose a **Profile** or adjust the units, enter a name in **Save as** and click **Save**. The picture shows a profile called `sky` with observed positions in arcseconds.

![Four adjustable unit categories and the Save as field](assets/webui_units_en.webp)

New **Images Data** snippets now include `UnitSetting = 'sky'`. In an existing file, add the line yourself and check the numbers. Changing profiles does not convert existing values. [Units and affected fields](GLADE_Manual_en.md#48h-units-unitsetting)

#### Cost Function

Save your `.dat` first so the dialog reads the latest model and image count. Choose a preset on the right or click **＋**. The upper pane lists available variables. Edit the formula below it.

![Cost Function variables, formula editor, presets and validation output](assets/webui_loss_en.webp)

Leave **Apply as** on `Loss` for a regular fit. Use `Loss_1`, `Loss_2` and `Loss_3` for the three rounds of [staged fitting](GLADE_Manual_en.md#45h-fine_tuning-experimental).

Name the preset and click **Validate** for a test calculation. **Save** activates the preset and inserts or replaces the formula in the open tab. **Click Save again in Editor** to write the file. With no file open, only the preset is saved and activated. [Loss syntax and precedence](GLADE_Manual_en.md#46-loss-function)

### ④ Editing area

Click a tab to switch files. **●** means unsaved changes. **Save** at the bottom right writes the current file. The tab’s **×** closes it. **Delete** at the bottom left removes the file from disk.

A number fixes a parameter. Use `{lower, upper}` to let the optimizer search a range. [Input syntax](GLADE_Manual_en.md#4-inputfile-syntax) · [Complete example](GLADE_Manual_en.md#41-complete-example)

## 3 Clave

Manage sources and lenses on the left and see the images on the right. Start with an empty canvas or right-click a model file in Editor and select **Import to Clave**.

![Clave toolbar, sources, lenses, image list, canvas and export button](assets/webui_clave_en.webp)

### ① Toolbar

- **CPU / GPU** selects the backend for Clave alone. If startup shows `Mock mode`, glafic failed to load and the CPU returns demonstration data.
- **Gear** opens the image grid settings. For close pairs, try a smaller `pix_poi` or larger `maxlev`, then click **Apply**. [Grid parameters](GLADE_Manual_en.md#42-constants)
- **Realtime Mode** recalculates as you drag. In **Stable Mode**, click **Calculate** at the bottom left after dragging. Wait for **Done** before exporting.

### ② Sources

Click **ADD SOURCE** to enter a point source’s redshift and coordinates `x, y` in arcseconds. Blue stars mark sources. Drag to reorder multiple sources. The first one is used for export. [Source coordinates](GLADE_Manual_en.md#43-image-data)

### ③ Lenses

Click **ADD LENS**, find a model and fill in its [parameters](GLADE_Manual_en.md#44-lens). Both dialogs offer text entry. Click to select a source or lens, double-click to edit. Hover for controls to reorder (**≡**), lock or remove (**×**).

### ④ Images

Once the scene has a source and a lens, this read-only list shows predicted positions in arcseconds and signed magnifications μ. The orange stars in the screenshot are numbered to match the list.

### ⑤ Canvas

Select a sidebar entry, then drag its blue star (source) or colored cross (lens). **Alt**-drag moves an object directly. Drag the circular handle on a selected lens to rotate it. Drag empty space to pan. The wheel changes the view without changing the grid resolution.

### ⑥ Export to GLADE

Click **Export to GLADE** at the bottom left. In Editor, click **⟳** and open `InputFiles/clave_*.dat`. Only the first source is active. Others appear as comments. All parameters are fixed. Before fitting real data, replace the simulated images and placeholder errors with measurements and uncertainties, then give each free parameter a range.
