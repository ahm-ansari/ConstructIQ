"""
scripts/cli.py
━━━━━━━━━━━━━━
ConstructIQ command-line interface.

Commands
--------
  seed           Seed the database with a default admin user
  ingest         Batch-ingest files from a source directory
  rebuild-index  Rebuild the Whoosh search index from the DB
  train          Train the ML classifier on labelled DB records
  purge          Hard-delete soft-deleted records older than N days
  stats          Print a quick statistics summary

Usage
-----
  python scripts/cli.py seed
  python scripts/cli.py ingest --source ./data/input --project "Chennai Heights" --project-type Apartments
  python scripts/cli.py rebuild-index
  python scripts/cli.py train
  python scripts/cli.py purge --days 30
  python scripts/cli.py stats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to sys.path so the package is importable
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _get_db_session():
    """Return a ready DB session (initialises DB if needed)."""
    from constructiq.core.models import build_engine, init_db, make_session_factory
    from constructiq.core.settings import get_settings
    settings = get_settings()
    engine   = build_engine(settings.database_url)
    init_db(engine)
    SM       = make_session_factory(engine)
    return SM()


# ═══════════════════════════════════════════════════════════════════════════
# seed
# ═══════════════════════════════════════════════════════════════════════════

def cmd_seed(args):
    from constructiq.api.rbac_system import UserService
    from constructiq.core.models import RoleEnum
    from constructiq.core.logger import configure_logging, get_logger
    configure_logging()
    log = get_logger("cli.seed")

    db = _get_db_session()
    svc = UserService(db)
    try:
        user = svc.create(
            username   = args.username,
            email      = args.email,
            full_name  = args.fullname,
            password   = args.password,
            role       = RoleEnum.Admin,
            department = "Administration",
        )
        print(f"✅ Admin user created: id={user.id} username={user.username}")
    except ValueError as exc:
        print(f"ℹ️  {exc}")
    finally:
        db.close()


# ═══════════════════════════════════════════════════════════════════════════
# ingest
# ═══════════════════════════════════════════════════════════════════════════

def cmd_ingest(args):
    from constructiq.ai.ai_classifier import get_classifier
    from constructiq.core.logger import configure_logging, get_logger
    from constructiq.core.models import FileRecord
    from constructiq.ingestion.ingestion_engine import ingest_directory
    from constructiq.search.search_engine import get_search_engine
    from constructiq.storage.metadata_manager import MetadataManager

    configure_logging()
    log = get_logger("cli.ingest")

    source = Path(args.source)
    if not source.exists():
        print(f"❌ Source directory not found: {source}")
        sys.exit(1)

    db = _get_db_session()

    # Collect existing hashes for dedup
    known_hashes = {r[0] for r in db.query(FileRecord.file_hash).filter_by(is_deleted=False)}
    print(f"📋 Known hashes in DB: {len(known_hashes)}")

    print(f"🔍 Scanning: {source}")
    payloads, summary = ingest_directory(source, known_hashes=known_hashes)
    print(
        f"📁 Scan complete → scanned={summary.total_scanned} "
        f"ingested={summary.total_ingested} "
        f"duplicates={summary.total_duplicates} "
        f"errors={summary.total_errors}"
    )

    if not payloads:
        print("ℹ️  No new files to process.")
        db.close()
        return

    clf    = get_classifier()
    mm     = MetadataManager(db)
    se     = get_search_engine()
    placed = 0

    print(f"🤖 Classifying and storing {len(payloads)} files…")
    for i, payload in enumerate(payloads, 1):
        try:
            clf_result = clf.classify(payload, project_name=args.project)
            record     = mm.place_file(
                payload, clf_result,
                project_name = args.project,
                change_note  = "CLI batch ingestion",
                move         = not args.copy,
            )
            db.commit()
            se.index_file(record)
            placed += 1

            if i % 10 == 0 or i == len(payloads):
                print(
                    f"  [{i:>4}/{len(payloads)}] {payload.original_filename} "
                    f"→ {clf_result.discipline}/{clf_result.category} "
                    f"(conf={clf_result.discipline_conf:.2f})"
                )
        except Exception as exc:
            log.error("Failed to place %s: %s", payload.original_filename, exc)
            db.rollback()

    print(f"\n✅ Ingestion complete: {placed}/{len(payloads)} files stored.")
    db.close()


# ═══════════════════════════════════════════════════════════════════════════
# rebuild-index
# ═══════════════════════════════════════════════════════════════════════════

def cmd_rebuild_index(_args):
    from constructiq.core.logger import configure_logging
    from constructiq.search.search_engine import get_search_engine
    configure_logging()
    db = _get_db_session()
    se = get_search_engine()
    n  = se.rebuild(db)
    print(f"✅ Search index rebuilt with {n} documents.")
    db.close()


# ═══════════════════════════════════════════════════════════════════════════
# train
# ═══════════════════════════════════════════════════════════════════════════

def cmd_train(_args):
    from constructiq.ai.ai_classifier import EnsembleClassifier, get_classifier
    from constructiq.core.logger import configure_logging
    from constructiq.core.models import FileRecord
    configure_logging()

    clf = get_classifier()
    if not isinstance(clf, EnsembleClassifier):
        print("⚠️  Classifier backend is not 'ensemble'. Change settings.yaml → ai.classifier_backend: ensemble")
        sys.exit(1)

    db      = _get_db_session()
    records = db.query(FileRecord).filter_by(is_deleted=False).all()
    training = [
        (
            (rec.extracted_text or rec.keywords or rec.original_filename),
            {
                "discipline":   rec.discipline.value,
                "project_type": rec.project_type.value,
                "category":     rec.category.value,
                "phase":        rec.phase.value,
            },
        )
        for rec in records
        if rec.extracted_text or rec.keywords
    ]

    if len(training) < 10:
        print(f"❌ Need at least 10 labelled records. Found {len(training)}.")
        db.close()
        sys.exit(1)

    print(f"🤖 Training on {len(training)} records…")
    accuracy = clf.ml_classifier.train(training)
    print("✅ Training complete!")
    for axis, acc in accuracy.items():
        print(f"   {axis:<20} accuracy = {acc:.3f}")
    db.close()


# ═══════════════════════════════════════════════════════════════════════════
# purge
# ═══════════════════════════════════════════════════════════════════════════

def cmd_purge(args):
    from constructiq.core.logger import configure_logging
    from constructiq.storage.version_control import VersionController
    configure_logging()
    db    = _get_db_session()
    vc    = VersionController(db)
    count = vc.purge_deleted(older_than_days=args.days)
    print(f"✅ Purged {count} soft-deleted records older than {args.days} days.")
    db.close()


# ═══════════════════════════════════════════════════════════════════════════
# stats
# ═══════════════════════════════════════════════════════════════════════════

def cmd_stats(_args):
    from constructiq.core.models import AuditLog, FileRecord, Project, User
    from sqlalchemy import func

    db = _get_db_session()

    total_files = db.query(FileRecord).filter_by(is_deleted=False).count()
    total_size  = db.query(func.sum(FileRecord.file_size_bytes)).filter_by(is_deleted=False).scalar() or 0
    ocr_count   = db.query(FileRecord).filter_by(is_deleted=False, ocr_used=True).count()
    projects    = db.query(Project).filter_by(is_active=True).count()
    users       = db.query(User).filter_by(is_active=True).count()
    audit_count = db.query(AuditLog).count()

    disc_rows = (
        db.query(FileRecord.discipline, func.count(FileRecord.id))
        .filter_by(is_deleted=False)
        .group_by(FileRecord.discipline)
        .all()
    )
    cat_rows = (
        db.query(FileRecord.category, func.count(FileRecord.id))
        .filter_by(is_deleted=False)
        .group_by(FileRecord.category)
        .all()
    )

    print("\n" + "═" * 50)
    print(" ConstructIQ – Platform Statistics")
    print("═" * 50)
    print(f"  Total Files     : {total_files:,}")
    print(f"  Total Storage   : {total_size / 1048576:.2f} MB")
    print(f"  OCR Processed   : {ocr_count}")
    print(f"  Active Projects : {projects}")
    print(f"  Active Users    : {users}")
    print(f"  Audit Events    : {audit_count:,}")
    print("\n  By Discipline:")
    for disc, cnt in sorted(disc_rows, key=lambda x: -x[1]):
        print(f"    {disc.value:<20} {cnt:>6} files")
    print("\n  By Category:")
    for cat, cnt in sorted(cat_rows, key=lambda x: -x[1]):
        print(f"    {cat.value:<20} {cnt:>6} files")
    print("═" * 50 + "\n")
    db.close()


# ═══════════════════════════════════════════════════════════════════════════
# generate-sample-data
# ═══════════════════════════════════════════════════════════════════════════

def cmd_generate_sample(args):
    """Create sample text files in the input directory for demo/testing."""
    from constructiq.core.logger import configure_logging
    configure_logging()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    samples = [
        ("Civil_Foundation_Drawing_GFC_Rev3.txt",
         "Civil structural foundation drawing good for construction. Reinforced concrete raft "
         "foundation 600mm thick. Pile layout as per geotechnical report GEO-001. Residential "
         "tower Block-A Chennai. Rebar Fe500 grade as per IS 13920. Footing depth 3.5m BGL."),

        ("Electrical_MDB_Panel_Layout_L3.txt",
         "Electrical panel MDB distribution board layout Level 3. LV switchgear 415V 50Hz. "
         "Cable schedule feeder circuits 630A incomer MCCB. Earthing as per IS 3043. "
         "Emergency lighting UPS backed 2hr autonomy. DG set 500kVA synchronisation panel."),

        ("HVAC_AHU_Schedule_Tower_B.txt",
         "HVAC air handling unit AHU schedule Tower B. Chilled water system 7/12 degree C. "
         "FCU fan coil unit list floor-wise. VRF system outdoor units rooftop. Ductwork "
         "GI rectangular 1.5mm as per SMACNA standard. Fresh air ventilation 10 ACH."),

        ("Plumbing_Sanitary_Drainage_B1.txt",
         "Plumbing sanitary drainage layout Basement Level 1. Soil waste pipe uPVC 110mm. "
         "Sump pump capacity 15 LPM submersible. Water supply riser GI medium class. "
         "Overhead tank 50000 litre RCC terrace. STP plant 100 KLD capacity."),

        ("Safety_HSE_Method_Statement_Excavation.txt",
         "Health safety environment HSE method statement for deep excavation works. Risk "
         "assessment confined space entry. PPE requirements hard hat safety shoes harness. "
         "Permit to work system excavation >1.5m depth. Emergency response procedure. "
         "Toolbox talk records to be maintained daily site safety meeting."),

        ("Residential_Villa_Project_Brief.txt",
         "Residential villa project brief for independent bungalow in ECR Chennai. Client: "
         "Mr Ramesh Kumar. Site area 5000 sqft. G+2 floors 4 bedrooms. Project type "
         "residential township row houses duplex. Estimated cost 1.2 Cr. Start date Jan 2025."),

        ("Commercial_IT_Park_Approval_NOC.txt",
         "Commercial IT park project approval NOC clearance from CMDA. Sanction order "
         "building permit reference BP/2024/1234. FSI 3.5 approved ground coverage 40 pct. "
         "Fire NOC from TNFRS. Environmental clearance SEIAA. OC occupancy certificate."),

        ("Electrical_LT_HT_Cable_Schedule.txt",
         "Electrical LV HV cable routing schedule. 11kV HT cable XLPE armoured 240 sqmm "
         "from substation to MDB. LT cable 4 core 150 sqmm aluminium conductor PVC. "
         "Cable tray ladder type 600mm wide GI hot dip galvanised. Bus bar 630A rating."),

        ("Civil_RCC_Column_Design_Calculation.txt",
         "Civil structural RCC column design calculation for G+10 residential apartment. "
         "IS 456 concrete M30 grade. Axial load 1800 kN. Column 450x600mm. Fe415 steel "
         "8T20 main bars 2L8 ties at 150mm spacing. Slenderness ratio check satisfied."),

        ("Project_Completion_Handover_Report.txt",
         "Project completion handover report as-built drawings. Close out documentation "
         "punchlist items resolved. Defect liability period 12 months warranty. "
         "O&M manuals submitted. Final inspection certificate obtained. Occupancy certificate "
         "received from local authority. Handover to client completed."),

        ("HVAC_Cooling_Load_Calculation.txt",
         "HVAC cooling load calculation as per ASHRAE 2017 handbook. Sensible heat gain "
         "roof 45 W/sqm. Solar through glass 150 W/sqm. Occupancy 0.1 person/sqm. "
         "Total cooling load 280 TR chiller plant. Coefficient of performance COP 5.6. "
         "Chilled water pump 22 kW condenser water pump 18.5 kW."),

        ("Structural_Steel_Drawing_Roof.txt",
         "Structural steel roof truss drawing for commercial warehouse span 30m. IS 800 "
         "design code. Column I section ISMB 450. Roof truss tubular RHS 150x75x5mm. "
         "Purlin Z section 150mm. Roof sheeting Colour coated Galvalume 0.5mm. "
         "Crane girder 10 tonne overhead EOT crane runway beam."),
    ]

    for fname, content in samples:
        (dest / fname).write_text(content, encoding="utf-8")

    print(f"✅ Generated {len(samples)} sample files in: {dest}")


# ═══════════════════════════════════════════════════════════════════════════
# Main parser
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        prog="constructiq",
        description="ConstructIQ – AI Construction Data Platform CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # seed
    p_seed = sub.add_parser("seed", help="Seed DB with default admin user")
    p_seed.add_argument("--username", default="admin12")
    p_seed.add_argument("--email",    default="admin12@constructiq.com")
    p_seed.add_argument("--fullname", default="System Administrator")
    p_seed.add_argument("--password", default="Admin@1234")

    # ingest
    p_ing = sub.add_parser("ingest", help="Batch-ingest files from a directory")
    p_ing.add_argument("--source",       required=True, help="Source directory to scan")
    p_ing.add_argument("--project",      default="Unassigned", help="Project name")
    p_ing.add_argument("--project-type", default="Others",     help="Project type")
    p_ing.add_argument("--copy",         action="store_true",  help="Copy files instead of moving")

    # rebuild-index
    sub.add_parser("rebuild-index", help="Rebuild Whoosh search index from DB")

    # train
    sub.add_parser("train", help="Train ML classifier on DB records")

    # purge
    p_purge = sub.add_parser("purge", help="Hard-delete old soft-deleted records")
    p_purge.add_argument("--days", type=int, default=30)

    # stats
    sub.add_parser("stats", help="Print platform statistics")

    # generate-sample-data
    p_gen = sub.add_parser("generate-sample-data", help="Create sample input files for demo")
    p_gen.add_argument("--dest", default="./data/input", help="Destination directory")

    args    = parser.parse_args()
    command = args.command.replace("-", "_")

    dispatch = {
        "seed":                cmd_seed,
        "ingest":              cmd_ingest,
        "rebuild_index":       cmd_rebuild_index,
        "train":               cmd_train,
        "purge":               cmd_purge,
        "stats":               cmd_stats,
        "generate_sample_data": cmd_generate_sample,
    }
    dispatch[command](args)


if __name__ == "__main__":
    main()
