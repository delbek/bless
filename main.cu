#include "Benchmark.cuh"

void printUsage(const i8* prog)
{
    std::cerr
        << "Usage: " << prog
        << " -d <directory> -g <graph_name>\n"
        << "  -d \t Absolute directory path under which your SSSP source files are located and to which BLEST will dump intermediate files (e.g, /home/blest/intermediate/)\n"
        << "  -g \t Graph name (e.g, GAP-twitter)\n";
}

Config parseArgs(i32 argc, i8** argv)
{
    std::string directory;
    std::string matrixName;

    auto requireValue = [&](i32& i, const i8* opt) -> std::string
    {
        if (i + 1 >= argc)
        {
            throw std::runtime_error(std::string("Missing value for ") + opt);
        }
        ++i;
        return std::string(argv[i]);
    };

    for (i32 i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        if (arg == "-h" || arg == "--help")
        {
            printUsage(argv[0]);
            std::exit(0);
        }
        else if (arg == "-d")
        {
            directory = requireValue(i, "-d");
        }
        else if (arg == "-g")
        {
            matrixName = requireValue(i, "-g");
        }
        else
        {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (directory.empty()) throw std::runtime_error("Missing required option: -d <directory>");
    if (matrixName.empty()) throw std::runtime_error("Missing required option: -g <graph_name>");

    return Config{directory, matrixName};
}

i32 main(i32 argc, i8** argv)
{
    try
    {
        Config config = parseArgs(argc, argv);
        Benchmark benchmark;
        benchmark.test(config);

        return 0;
    }
    catch (const std::exception& e)
    {
        printUsage(argv[0]);
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
