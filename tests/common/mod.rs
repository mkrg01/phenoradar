/// Fixtures that inspect uncompressed reports opt in explicitly. Some
/// tests use just the first part of an example, before the output options.
pub fn plain(yaml: &str) -> String {
    let mut config = String::from("output_compression: none\n");
    config.extend(
        yaml.split_inclusive('\n')
            .filter(|s| !s.starts_with("output_compression:")),
    );
    config
}
