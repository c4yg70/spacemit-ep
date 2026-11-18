lint = {
    "disabled_codes": [
        "C0103",  # naming: CMake uses mixed-case and __private vars by convention
        "C0111",  # missing docstring: not standard in CMake projects
        "C0113",  # missing COMMENT: not standard in CMake projects
        "C0301",  # line too long: CMake paths routinely exceed 80 chars
    ]
}
