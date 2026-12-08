
#include <opencv2/opencv.hpp>
#include <omp.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// -----------------------------------------
// 9-TAP GAUSSIAN KERNEL
// -----------------------------------------

const float kernel[9] = {
    0.027630f,
    0.066283f,
    0.123832f,
    0.180174f,
    0.204163f,
    0.180174f,
    0.123832f,
    0.066283f,
    0.027630f
};

// -----------------------------------------
// GRAYSCALE CONVERSION
// -----------------------------------------

cv::Mat grayscale(const cv::Mat& input, bool parallel)
{
    cv::Mat output(input.rows, input.cols, CV_8UC1);

    #pragma omp parallel for schedule(static) if(parallel)
    for (int y = 0; y < input.rows; y++)
    {
        const cv::Vec3b* inputRow = input.ptr<cv::Vec3b>(y);
        unsigned char* outputRow = output.ptr<unsigned char>(y);

        for (int x = 0; x < input.cols; x++)
        {
            unsigned char blue = inputRow[x][0];
            unsigned char green = inputRow[x][1];
            unsigned char red = inputRow[x][2];

            float gray =
                0.114f * blue +
                0.587f * green +
                0.299f * red;

            outputRow[x] =
                cv::saturate_cast<unsigned char>(gray);
        }
    }

    return output;
}

// -----------------------------------------
// GAUSSIAN BLUR - COLOUR IMAGE
// Separable 9x9 Gaussian filter
// -----------------------------------------

cv::Mat gaussianBlur(const cv::Mat& input, bool parallel)
{
    cv::Mat horizontal(input.rows, input.cols, CV_32FC3);
    cv::Mat output(input.rows, input.cols, CV_8UC3);

    const int radius = 4;

    // HORIZONTAL PASS
    #pragma omp parallel for schedule(static) if(parallel)
    for (int y = 0; y < input.rows; y++)
    {
        const cv::Vec3b* inputRow = input.ptr<cv::Vec3b>(y);
        cv::Vec3f* horizontalRow = horizontal.ptr<cv::Vec3f>(y);

        for (int x = 0; x < input.cols; x++)
        {
            cv::Vec3f sum(0, 0, 0);

            for (int k = -radius; k <= radius; k++)
            {
                int px = std::clamp(
                    x + k, 0, input.cols - 1
                );

                cv::Vec3b pixel = inputRow[px];

                for (int c = 0; c < 3; c++)
                {
                    sum[c] += kernel[k + radius] * pixel[c];
                }
            }

            horizontalRow[x] = sum;
        }
    }

    // VERTICAL PASS
    #pragma omp parallel for schedule(static) if(parallel)
    for (int y = 0; y < input.rows; y++)
    {
        cv::Vec3b* outputRow = output.ptr<cv::Vec3b>(y);

        for (int x = 0; x < input.cols; x++)
        {
            cv::Vec3f sum(0, 0, 0);

            for (int k = -radius; k <= radius; k++)
            {
                int py = std::clamp(
                    y + k, 0, input.rows - 1
                );

                cv::Vec3f pixel =
                    horizontal.at<cv::Vec3f>(py, x);

                for (int c = 0; c < 3; c++)
                {
                    sum[c] += kernel[k + radius] * pixel[c];
                }
            }

            outputRow[x] = cv::Vec3b(
                cv::saturate_cast<unsigned char>(sum[0]),
                cv::saturate_cast<unsigned char>(sum[1]),
                cv::saturate_cast<unsigned char>(sum[2])
            );
        }
    }

    return output;
}

// -----------------------------------------
// EXECUTION TIME MEASUREMENT
// -----------------------------------------

template <typename Function>
double measureTime(Function function)
{
    function(); // Warm-up run

    const int repetitions = 5;
    double totalTime = 0.0;

    for (int i = 0; i < repetitions; i++)
    {
        auto start = std::chrono::steady_clock::now();

        function();

        auto end = std::chrono::steady_clock::now();

        totalTime +=
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();
    }

    return totalTime / repetitions;
}

// -----------------------------------------
// CREATE UNIQUE OUTPUT NAME
// -----------------------------------------

std::string getOutputName(const fs::path& imagePath)
{
    fs::path relativePath = fs::relative(imagePath, "images");

    relativePath.replace_extension();

    std::string name = relativePath.generic_string();

    // Replace folder separators with underscores
    std::replace(name.begin(), name.end(), '/', '_');

    return name;
}

// -----------------------------------------
// MAIN PROGRAM
// -----------------------------------------

int main()
{
    std::cout << "\n====================================\n";
    std::cout << " IMAGE FILTERING HPC PROJECT\n";
    std::cout << "====================================\n";

    // CHECK INPUT FOLDER
    if (!fs::exists("images"))
    {
        std::cerr << "Error: images folder not found!\n";
        return 1;
    }

    // -------------------------------------
    // AUTOMATICALLY FIND ALL INPUT IMAGES
    // -------------------------------------

    std::vector<fs::path> imageFiles;

    for (const auto& entry : fs::recursive_directory_iterator("images"))
    {
        if (!entry.is_regular_file())
            continue;

        std::string extension =
            entry.path().extension().string();

        std::transform(
            extension.begin(),
            extension.end(),
            extension.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            }
        );

        if (extension == ".jpg" ||
            extension == ".jpeg" ||
            extension == ".png" ||
            extension == ".bmp" ||
            extension == ".tif" ||
            extension == ".tiff" ||
            extension == ".webp")
        {
            imageFiles.push_back(entry.path());
        }
    }

    std::sort(imageFiles.begin(), imageFiles.end());

    if (imageFiles.empty())
    {
        std::cerr << "No supported images found in images folder!\n";
        return 1;
    }

    std::cout << "Images found: " << imageFiles.size() << "\n";

    // -------------------------------------
    // DELETE OLD OUTPUTS
    // -------------------------------------

    if (fs::exists("output"))
    {
        fs::remove_all("output");
    }

    fs::create_directories("output");

    // -------------------------------------
    // BENCHMARK CONFIGURATION
    // -------------------------------------

    std::vector<double> scales = {
        0.5, 1.0, 2.0
    };

    std::vector<int> threadCounts = {
        1, 2, 4, 8
    };

    // -------------------------------------
    // CREATE FRESH CSV FILE
    // -------------------------------------

    std::ofstream csv("results.csv");

    if (!csv.is_open())
    {
        std::cerr << "Could not create results.csv!\n";
        return 1;
    }

    csv << "Image,Width,Height,Filter,Mode,Threads,"
           "Time_ms,Speedup,Efficiency\n";

    csv << std::fixed << std::setprecision(4);

    // -------------------------------------
    // PROCESS EVERY IMAGE
    // -------------------------------------

    for (const auto& imagePath : imageFiles)
    {
        cv::Mat original = cv::imread(
            imagePath.string(),
            cv::IMREAD_COLOR
        );

        if (original.empty())
        {
            std::cout << "\nSkipping unreadable image: "
                      << imagePath << "\n";
            continue;
        }

        std::string imageName = getOutputName(imagePath);

        std::cout << "\n------------------------------------\n";
        std::cout << "Processing: " << imagePath << "\n";
        std::cout << "------------------------------------\n";

        // TEST THREE IMAGE SIZES
        for (double scale : scales)
        {
            int newWidth = std::max(
                1,
                static_cast<int>(
                    std::round(original.cols * scale)
                )
            );

            int newHeight = std::max(
                1,
                static_cast<int>(
                    std::round(original.rows * scale)
                )
            );

            cv::Mat resized;

            cv::resize(
                original,
                resized,
                cv::Size(newWidth, newHeight)
            );

            std::cout << "\nImage size: "
                      << newWidth << " x "
                      << newHeight
                      << " (" << scale << "x)\n";

            // =================================
            // GRAYSCALE - SEQUENTIAL
            // =================================

            cv::Mat graySequential;

            double graySequentialTime = measureTime([&]() {
                graySequential = grayscale(resized, false);
            });

            csv << imageName << ","
                << newWidth << ","
                << newHeight << ","
                << "Grayscale,Sequential,1,"
                << graySequentialTime
                << ",1.0000,1.0000\n";

            if (scale == 1.0)
            {
                cv::imwrite(
                    "output/" + imageName +
                    "_gray_sequential.png",
                    graySequential
                );
            }

            // =================================
            // GRAYSCALE - OPENMP
            // =================================

            for (int threads : threadCounts)
            {
                omp_set_num_threads(threads);

                cv::Mat grayParallel;

                double parallelTime = measureTime([&]() {
                    grayParallel = grayscale(resized, true);
                });

                double speedup =
                    graySequentialTime / parallelTime;

                double efficiency =
                    speedup / threads;

                csv << imageName << ","
                    << newWidth << ","
                    << newHeight << ","
                    << "Grayscale,OpenMP,"
                    << threads << ","
                    << parallelTime << ","
                    << speedup << ","
                    << efficiency << "\n";

                // Save only 4-thread output
                if (scale == 1.0 && threads == 4)
                {
                    cv::imwrite(
                        "output/" + imageName +
                        "_gray_openmp.png",
                        grayParallel
                    );
                }
            }

            // =================================
            // GAUSSIAN - SEQUENTIAL
            // =================================

            cv::Mat blurSequential;

            double blurSequentialTime = measureTime([&]() {
                blurSequential =
                    gaussianBlur(resized, false);
            });

            csv << imageName << ","
                << newWidth << ","
                << newHeight << ","
                << "GaussianBlur,Sequential,1,"
                << blurSequentialTime
                << ",1.0000,1.0000\n";

            if (scale == 1.0)
            {
                cv::imwrite(
                    "output/" + imageName +
                    "_blur_sequential.png",
                    blurSequential
                );
            }

            // =================================
            // GAUSSIAN - OPENMP
            // =================================

            for (int threads : threadCounts)
            {
                omp_set_num_threads(threads);

                cv::Mat blurParallel;

                double parallelTime = measureTime([&]() {
                    blurParallel =
                        gaussianBlur(resized, true);
                });

                double speedup =
                    blurSequentialTime / parallelTime;

                double efficiency =
                    speedup / threads;

                csv << imageName << ","
                    << newWidth << ","
                    << newHeight << ","
                    << "GaussianBlur,OpenMP,"
                    << threads << ","
                    << parallelTime << ","
                    << speedup << ","
                    << efficiency << "\n";

                // Save only 4-thread output
                if (scale == 1.0 && threads == 4)
                {
                    cv::imwrite(
                        "output/" + imageName +
                        "_blur_openmp.png",
                        blurParallel
                    );
                }
            }
        }
    }

    csv.close();

    // -------------------------------------
    // COMPLETION
    // -------------------------------------

    std::cout << "\n====================================\n";
    std::cout << " ALL IMAGES PROCESSED SUCCESSFULLY!\n";
    std::cout << "====================================\n";

    std::cout << "Total input images: "
              << imageFiles.size() << "\n";

    std::cout << "Output images saved in: output/\n";
    std::cout << "Benchmark results saved in: results.csv\n";

    return 0;
}
