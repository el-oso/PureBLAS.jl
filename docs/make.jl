using Documenter, DocumenterVitepress, PureBLAS

makedocs(;
    sitename = "PureBLAS.jl",
    authors = "el_oso",
    modules = [PureBLAS],
    warnonly = true,
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/el-oso/PureBLAS.jl",
        devbranch = "master",
        devurl = "dev",
    ),
    draft = false,
    source = "src",
    build = "build",
    # GROUPED ON PURPOSE. DocumenterVitepress puts every TOP-LEVEL entry in the navbar, and ten
    # flat entries with names this long do not fit: the menu ran over the site title (rendering
    # "DesignPureBLAS.jl") on a narrow window and off the right edge on a wide one. A nested
    # `name => [...]` becomes a navbar dropdown instead (vitepress_config.jl `pagelist2str`),
    # so grouping keeps the bar to five short items. The sidebar still lists every page, which
    # is what the flat navbar was duplicating.
    pages = [
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Internals" => [
            "How It Works" => "how_it_works.md",
            "Vectors and Matrix–Vector Products" => "bandwidth_bound.md",
            "Design" => "design.md",
            "Scratch Arena" => "arena.md",
            "SIMD & Hardware Adaptation" => "simd.md",
            "Dual Numbers (forward-mode AD)" => "dual.md",
            "Dual BLAS-2" => "dual_l2.md",
            "Dual BLAS-3" => "dual_l3.md",
            "Dual LAPACK" => "dual_lp.md",
        ],
        "Tuning" => [
            "Tuning Constants" => "tuning.md",
            "Knob Registry" => "knobs.md",
        ],
        "Performance" => [
            "Benchmarks" => "performance.md",
            "Apple Silicon" => "performance_apple.md",
            "Multi-threading" => "threading.md",
            "Comparison with faer" => "performance_faer.md",
            "LAPACK/BLAS Coverage" => "coverage.md",
            "Methodology & Provenance" => "methodology.md",
            "Performance Notes" => "notes.md",
        ],
    ],
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/el-oso/PureBLAS.jl",
    devbranch = "master",
    push_preview = true,
)
