//! Match the importance ranking, but measure separation in unseen groups.
//! Groups, not folds, receive equal weight, even with a repeated plan.
use super::*;

pub struct Contrasts {
    pub rows: Vec<Row>,
    pub groups: Vec<String>,
    pub values: Vec<Vec<Option<f64>>>,
}
#[derive(Deserialize)]
struct Contrast {
    condition: String,
    training_group_count: String,
    group_id: String,
    feature: String,
    cv_contribution: Option<f64>,
}
pub(super) fn load(dir: &Reports, top: &models::Top, data: &mut Data) -> Result<()> {
    let mut lookups = BTreeMap::new();
    for ((stage, condition), rows) in top {
        if *stage == "cv" {
            let positions: BTreeMap<_, _> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| (r.id.as_str(), i))
                .collect();
            lookups.insert(condition.as_str(), (positions, rows));
        }
    }
    if lookups.is_empty() {
        return Ok(());
    }
    let mut tables = BTreeMap::<String, BTreeMap<String, Vec<(f64, usize)>>>::new();
    dir.read("cv/cv_contribution_by_group", |r: Contrast| {
        if r.training_group_count != "all" {
            return Ok(());
        }
        let Some((ids, rows)) = lookups.get(r.condition.as_str()) else {
            return Ok(());
        };
        let Some(&i) = ids.get(r.feature.as_str()) else {
            return Ok(());
        };
        let entry = tables
            .entry(r.condition)
            .or_default()
            .entry(r.group_id)
            .or_insert_with(|| vec![(0., 0); rows.len()]);
        if let Some(x) = r.cv_contribution {
            entry[i].0 += x;
            entry[i].1 += 1;
        }
        Ok(())
    })?;
    for (condition, table) in tables {
        let mut groups: Vec<_> = table.keys().cloned().collect();
        groups.sort_by(|a, b| compare(a, b));
        let rows = lookups[condition.as_str()].1.clone();
        let values: Vec<Vec<_>> = (0..rows.len())
            .map(|i| {
                groups
                    .iter()
                    .map(|id| {
                        let (sum, n) = table[id][i];
                        if n > 0 { Some(sum / n as f64) } else { None }
                    })
                    .collect()
            })
            .collect();
        if values.iter().flatten().any(Option::is_some) {
            let key = Key {
                coefficient_group: None,
                stage: "cv",
                condition,
                collection: String::new(),
                kind: "cv_contribution_by_group_heatmap",
            };
            data.panels.insert(
                key,
                Panel::Contrasts(Contrasts {
                    rows,
                    groups,
                    values,
                }),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_groups_average_within_group_before_plotting() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("cv")).unwrap();
        std::fs::write(
            d.path().join("cv/cv_contribution_by_group.tsv"),
            concat!(
                "condition\ttraining_group_count\tgroup_id\tfeature\tcv_contribution\n",
                "A\tall\t10\tOG\t\nA\tall\t2\tOG\t2\nA\tall\t2\tOG\t-4\n",
                "A\tall\t1\tOG\t0\nB\tall\t1\tOG\t5\nA\t1\t1\tOG\t5\n"
            ),
        )
        .unwrap();
        let mut top = models::Top::default();
        top.insert(
            ("cv", "A".into()),
            vec![Row {
                id: "OG".into(),
                label: "OG".into(),
                coefficient: None,
            }],
        );
        let mut data = Data::default();
        load(&Reports::current(d.path()), &top, &mut data).unwrap();
        let Panel::Contrasts(c) = data.panels.values().next().unwrap() else {
            panic!()
        };
        assert_eq!(c.groups, ["1", "2", "10"]);
        assert_eq!(c.values[0], [Some(0.), Some(-1.), None]);
    }
}
