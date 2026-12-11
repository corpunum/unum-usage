//! Integration test: every JSONL row the crate writes must conform to schema/row.schema.json.
//!
//! The schema's "required" array is the contract; rows must carry exactly those keys
//! (the schema sets additionalProperties: false) with the documented types.

use std::fs;
use std::path::PathBuf;

fn required_keys() -> Vec<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("schema/row.schema.json");
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let schema: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let req = schema["required"]
        .as_array()
        .expect("schema must have a required array");
    req.iter()
        .map(|v| {
            v.as_str()
                .expect("required entries must be strings")
                .to_string()
        })
        .collect()
}

/// ts must be exactly YYYY-MM-DDTHH:MM:SS.mmmZ, verified position by position.
fn assert_ts(ts: &str) {
    let b = ts.as_bytes();
    assert_eq!(b.len(), 24, "ts must be 24 chars, got {ts:?}");
    let digit = |i: usize| assert!(b[i].is_ascii_digit(), "digit expected at {i} in {ts:?}");
    for i in 0..4 {
        digit(i);
    }
    assert_eq!(b[4], b'-', "year-month separator in {ts:?}");
    for i in 5..7 {
        digit(i);
    }
    assert_eq!(b[7], b'-', "month-day separator in {ts:?}");
    for i in 8..10 {
        digit(i);
    }
    assert_eq!(b[10], b'T', "date-time separator in {ts:?}");
    for i in 11..13 {
        digit(i);
    }
    assert_eq!(b[13], b':', "hour-minute separator in {ts:?}");
    for i in 14..16 {
        digit(i);
    }
    assert_eq!(b[16], b':', "minute-second separator in {ts:?}");
    for i in 17..19 {
        digit(i);
    }
    assert_eq!(b[19], b'.', "fractional separator in {ts:?}");
    for i in 20..23 {
        digit(i);
    }
    assert_eq!(b[23], b'Z', "ts must end with literal Z: {ts:?}");
}

fn assert_row(row: &serde_json::Value, required: &[String]) {
    let obj = row.as_object().expect("row must be a JSON object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort();
    let mut want: Vec<&str> = required.iter().map(String::as_str).collect();
    want.sort();
    assert_eq!(
        keys, want,
        "row key set must equal the schema required set exactly"
    );

    let ts = row["ts"]
        .as_str()
        .unwrap_or_else(|| panic!("ts missing or not a string: {row}"));
    assert_ts(ts);

    for field in ["engine", "kind", "name"] {
        assert!(
            row[field].as_str().is_some(),
            "{field} must be a string: {row}"
        );
    }
    assert!(row["ok"].as_bool().is_some(), "ok must be a bool: {row}");
    assert!(
        row["ms"].as_u64().is_some(),
        "ms must be an unsigned integer: {row}"
    );

    let name = row["name"].as_str().unwrap();
    assert!(
        name.chars().all(|c| !c.is_control()),
        "name must contain no control chars: {name:?}"
    );
}

#[test]
fn rows_conform_to_row_schema() {
    let dir = std::env::temp_dir().join(format!("uu-schema-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    std::env::set_var("UNUM_USAGE_DIR", &dir);

    usage::count("alpha", "cmd", "alpha_ok", true, 42);
    usage::count("alpha", "route", "alpha_fail", false, 7);
    usage::count("beta", "cmd", "with\nnewlines\tand\ttabs", true, 0);
    usage::flush();

    let required = required_keys();
    assert!(
        !required.is_empty(),
        "schema required array must not be empty"
    );

    let mut jsonl: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("usage dir must exist after flush")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "jsonl").unwrap_or(false))
        .collect();
    jsonl.sort();
    assert!(
        !jsonl.is_empty(),
        "crate must have written at least one .jsonl file"
    );

    let mut rows_checked = 0;
    let mut saw_fail = false;
    let mut saw_stripped_name = false;
    for path in &jsonl {
        let text =
            fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (i, line) in text.lines().enumerate() {
            let row: serde_json::Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("{} line {}: {e}", path.display(), i + 1));
            assert_row(&row, &required);
            if row["ok"] == serde_json::Value::Bool(false) {
                saw_fail = true;
            }
            if row["name"].as_str() == Some("withnewlinesandtabs") {
                saw_stripped_name = true;
            }
            rows_checked += 1;
        }
    }

    assert!(
        rows_checked >= 2,
        "expected at least 2 rows, checked {rows_checked}"
    );
    assert!(saw_fail, "expected an ok=false row among emitted rows");
    assert!(
        saw_stripped_name,
        "control chars in name must be stripped to \"withnewlinesandtabs\""
    );

    let _ = fs::remove_dir_all(&dir);
}
