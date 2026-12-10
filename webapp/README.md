# SkinCare AI website (thesis project)

Login / sign up, upload a skin image + symptoms (English or Bengali), get the prediction,
and everything is saved per user in a database so you can search it later.

## 1. Put the folder in your project
Copy the `webapp` folder into your project folder, next to model.py and config.py:

    skin_disease_fl-HAM\
        model.py  config.py  preprocess.py  ...
        checkpoints\best_global_model_cnxs256.pt     <- the final model (918 MB)
        webapp\                                      <- this folder

## 2. Install once
    pip install flask   (or: pip install -r webapp\requirements_web.txt)
(torch, torchvision, transformers, Pillow are already installed from your project's requirements.txt)

## 3. Run
Windows: double-click `webapp\run_website.bat`   (or in the terminal: `webapp\run_website.bat`)
Other:   BACKBONE=convnext_small IMAGE_SIZE=256 python webapp/app.py

Open http://127.0.0.1:5000

First start is slow (it loads the 918 MB model and downloads the ConvNeXt/mBERT base weights once, internet needed).
If the terminal says "DEMO MODE", the checkpoint was not found: check the file name/location.

## Settings (optional environment variables)
- MODEL_PATH   full path to a checkpoint (default: checkpoints\best_global_model_cnxs256.pt)
- PROJECT_DIR  project folder (default: parent of webapp)
- PORT         default 5000
- SECRET_KEY   default: auto-generated in webapp\instance\secret.key

## Admin panel
Open http://127.0.0.1:5000/admin (the "Admin" link appears in the top bar for admins).
- The FIRST account ever created becomes admin automatically.
- Make an existing user admin:  python webapp\make_admin.py email@example.com   (add --remove to undo)
- Or set ADMIN_EMAILS=a@x.com,b@y.com before starting.
Admin can: see statistics, see all users (block/unblock, make/remove admin, reset password, delete a user with all data),
see/search/filter all scans (view, delete), and export all scans as CSV.
Admins can see every user's photos and notes, so treat the data as patient information.

## Where is the data?
- Database: webapp\instance\skincare.db (SQLite, passwords are hashed)
- Photos:   webapp\uploads\<user id>\
Each user can only see their own scans. Delete a scan in History and its photo is removed too.

## Notes
- Research prototype, not a medical diagnosis (shown on every result).
- Confidence below 70% shows a warning (about 51% accuracy in that range in the thesis analysis).
- Do not expose this site to the internet as it is (no HTTPS, development server).
