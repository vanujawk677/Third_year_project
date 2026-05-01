#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ============================================================
//                CONSTANTS & FOLDER SETUP
// ============================================================

constexpr uchar AIR = 0;
constexpr uchar BONE = 45;
constexpr uchar FAT = 48;
constexpr uchar MUSCLE = 49;
constexpr uchar SKIN = 51;

constexpr uchar VAT = 148;
constexpr uchar SAT = 149;

// ============================================================
//                COLOUR SCHEME (BGR) + LEGEND
// ============================================================

const cv::Vec3b COL_AIR{0, 0, 0};
const cv::Vec3b COL_BONE{148, 196, 214};
const cv::Vec3b COL_MUSCLE{11, 13, 135};
const cv::Vec3b COL_SKIN{6, 74, 191};

const cv::Vec3b COL_VAT{0, 120, 255};      // orange
const cv::Vec3b COL_SAT{0, 255, 255};      // yellow

const cv::Vec3b COL_OTHER{184, 7, 172};     // purple
const cv::Vec3b COL_LEGACY_FAT{6, 167, 191};

// ============================================================
//                UTILITIES
// ============================================================

static int roundToInt(float v) {
    return static_cast<int>(std::lround(v));
}

static double clampDouble(double v, double lo, double hi) {
    return std::max(lo, std::min(v, hi));
}

static cv::Mat makeKernel(int k) {
    k = std::max(1, k);
    if (k % 2 == 0) ++k;
    return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
}

static cv::Mat maskEq(const cv::Mat& img, uchar value) {
    cv::Mat m;
    cv::compare(img, value, m, cv::CMP_EQ);
    return m;
}

static cv::Mat maskNe(const cv::Mat& img, uchar value) {
    cv::Mat m;
    cv::compare(img, value, m, cv::CMP_NE);
    return m;
}

static cv::Mat maskNot(const cv::Mat& m) {
    cv::Mat out;
    cv::bitwise_not(m, out);
    return out;
}

static cv::Mat maskAnd(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_and(a, b, out);
    return out;
}

static cv::Mat maskOr(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_or(a, b, out);
    return out;
}

static cv::Mat isinMask(const cv::Mat& img, const std::vector<uchar>& values) {
    cv::Mat out = cv::Mat::zeros(img.size(), CV_8U);
    for (uchar v : values) {
        cv::Mat m = maskEq(img, v);
        cv::bitwise_or(out, m, out);
    }
    return out;
}

static void setWhere(cv::Mat& img, const cv::Mat& mask, uchar value) {
    img.setTo(cv::Scalar(value), mask);
}

static cv::Mat maskFloatGreaterEqual(const cv::Mat& f32, float value) {
    cv::Mat m;
    cv::compare(f32, value, m, cv::CMP_GE);
    return m;
}

static cv::Mat maskFloatLess(const cv::Mat& f32, float value) {
    cv::Mat m;
    cv::compare(f32, value, m, cv::CMP_LT);
    return m;
}

// ============================================================
//                PGM READER ROBUST-ish: P2 / P5
// ============================================================

static bool readToken(std::ifstream& in, std::string& token) {
    token.clear();
    char c;

    while (in.get(c)) {
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        if (c == '#') {
            std::string discard;
            std::getline(in, discard);
            continue;
        }
        token.push_back(c);
        break;
    }

    if (token.empty()) return false;

    while (in.get(c)) {
        if (std::isspace(static_cast<unsigned char>(c))) break;
        if (c == '#') {
            std::string discard;
            std::getline(in, discard);
            break;
        }
        token.push_back(c);
    }

    return true;
}

static cv::Mat readPgm(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Could not open " + path.string());
    }

    std::string magic, tok;
    if (!readToken(in, magic)) {
        throw std::runtime_error("Empty file: " + path.string());
    }
    if (magic != "P5" && magic != "P2") {
        throw std::runtime_error(path.string() + " is not a PGM file, magic=" + magic);
    }

    if (!readToken(in, tok)) throw std::runtime_error("Missing width in " + path.string());
    int width = std::stoi(tok);
    if (!readToken(in, tok)) throw std::runtime_error("Missing height in " + path.string());
    int height = std::stoi(tok);
    if (!readToken(in, tok)) throw std::runtime_error("Missing maxval in " + path.string());
    int maxval = std::stoi(tok);

    if (width <= 0 || height <= 0 || maxval <= 0) {
        throw std::runtime_error("Invalid PGM header in " + path.string());
    }

    cv::Mat out(height, width, CV_8U);
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);

    if (magic == "P5") {
        if (maxval <= 255) {
            std::vector<uchar> data(n);
            in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(n));
            if (static_cast<size_t>(in.gcount()) != n) {
                throw std::runtime_error("Unexpected EOF in raster of " + path.string());
            }
            std::memcpy(out.data, data.data(), n);
        } else {
            std::vector<uint16_t> vals(n);
            uint16_t maxSeen = 0;
            for (size_t i = 0; i < n; ++i) {
                unsigned char bytes[2];
                in.read(reinterpret_cast<char*>(bytes), 2);
                if (!in) throw std::runtime_error("Unexpected EOF in 16-bit raster of " + path.string());
                uint16_t v = static_cast<uint16_t>((bytes[0] << 8) | bytes[1]);
                vals[i] = v;
                maxSeen = std::max(maxSeen, v);
            }

            uchar* dst = out.data;
            if (maxSeen <= 255) {
                for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uchar>(vals[i]);
            } else {
                float scale = 255.0f / static_cast<float>(maxSeen);
                for (size_t i = 0; i < n; ++i) dst[i] = cv::saturate_cast<uchar>(vals[i] * scale);
            }
        }
    } else {
        std::vector<uint16_t> vals;
        vals.reserve(n);
        while (vals.size() < n && readToken(in, tok)) {
            vals.push_back(static_cast<uint16_t>(std::stoi(tok)));
        }
        if (vals.size() != n) {
            throw std::runtime_error("Unexpected EOF in ASCII raster of " + path.string());
        }

        uint16_t maxSeen = vals.empty() ? 0 : *std::max_element(vals.begin(), vals.end());
        uchar* dst = out.data;
        if (maxSeen <= 255) {
            for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uchar>(vals[i]);
        } else {
            float scale = 255.0f / static_cast<float>(maxSeen);
            for (size_t i = 0; i < n; ++i) dst[i] = cv::saturate_cast<uchar>(vals[i] * scale);
        }
    }

    return out;
}

static fs::path getLayerFilename(const fs::path& folder, int layerNum) {
    char name[64];
    std::snprintf(name, sizeof(name), "v1_%04d.pgm", layerNum);
    return folder / name;
}

static cv::Mat loadLayer(const fs::path& folder, int layerNum) {
    fs::path path = getLayerFilename(folder, layerNum);
    if (!fs::exists(path)) {
        throw std::runtime_error("Could not find " + path.string());
    }
    return readPgm(path);
}

// ============================================================
//                MORPHO / SHAPE HELPERS
// ============================================================

static cv::Mat largestFilledExternal(const cv::Mat& maskU8) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(maskU8.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    cv::Mat filled = cv::Mat::zeros(maskU8.size(), CV_8U);
    if (contours.empty()) return filled;

    auto it = std::max_element(
        contours.begin(), contours.end(),
        [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); }
    );

    cv::drawContours(filled, std::vector<std::vector<cv::Point>>{*it}, -1, cv::Scalar(255), cv::FILLED);
    return filled;
}

static cv::Mat solidBodySilhouette(const cv::Mat& labelImg, int closeK = 7) {
    cv::Mat body = maskNe(labelImg, AIR);
    cv::morphologyEx(body, body, cv::MORPH_CLOSE, makeKernel(closeK), cv::Point(-1, -1), 1);
    cv::Mat filled = largestFilledExternal(body);

    if (cv::countNonZero(filled) == 0) return body;
    return filled;
}

static cv::Mat getKnownOrganMask(const cv::Mat& labelImg) {
    cv::Mat known = isinMask(labelImg, {AIR, BONE, FAT, MUSCLE, SKIN, VAT, SAT});
    return maskNot(known);
}

static cv::Mat fillAnyInternalAirWithVat(const cv::Mat& labelImg) {
    cv::Mat out = labelImg.clone();
    cv::Mat solid = solidBodySilhouette(out, 7);
    cv::Mat air = maskEq(out, AIR);
    setWhere(out, maskAnd(solid, air), VAT);
    return out;
}

static cv::Mat rebuildSkinOuterOnly(const cv::Mat& labelImg) {
    cv::Mat out = labelImg.clone();
    setWhere(out, maskEq(out, SKIN), AIR);

    cv::Mat solid = solidBodySilhouette(out, 7);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(solid.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return out;

    auto it = std::max_element(
        contours.begin(), contours.end(),
        [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); }
    );

    cv::Mat skinMask = cv::Mat::zeros(solid.size(), CV_8U);
    cv::drawContours(skinMask, std::vector<std::vector<cv::Point>>{*it}, -1, cv::Scalar(255), 1);
    setWhere(out, skinMask, SKIN);
    return out;
}

struct SolidAndDistance {
    cv::Mat solid; // CV_8U 0/255
    cv::Mat dist;  // CV_32F
};

static SolidAndDistance computeDistFromOuterBoundary(const cv::Mat& labelImg) {
    cv::Mat solid = solidBodySilhouette(labelImg, 7);
    cv::Mat dist;
    cv::distanceTransform(solid, dist, cv::DIST_L2, 3);
    dist.convertTo(dist, CV_32F);
    return {solid, dist};
}

static cv::Mat translateComponents(const cv::Mat& mask, const cv::Mat& shiftX, const cv::Mat& shiftY) {
    const int h = mask.rows;
    const int w = mask.cols;

    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    cv::Mat moved = cv::Mat::zeros(mask.size(), CV_8U);

    for (int lab = 1; lab < numLabels; ++lab) {
        double cx = centroids.at<double>(lab, 0);
        double cy = centroids.at<double>(lab, 1);

        int cxI = std::clamp(static_cast<int>(std::lround(cx)), 0, w - 1);
        int cyI = std::clamp(static_cast<int>(std::lround(cy)), 0, h - 1);

        int dx = roundToInt(shiftX.at<float>(cyI, cxI));
        int dy = roundToInt(shiftY.at<float>(cyI, cxI));

        for (int y = 0; y < h; ++y) {
            const int* row = labels.ptr<int>(y);
            for (int x = 0; x < w; ++x) {
                if (row[x] != lab) continue;
                int x2 = x + dx;
                int y2 = y + dy;
                if (x2 >= 0 && x2 < w && y2 >= 0 && y2 < h) {
                    moved.at<uchar>(y2, x2) = 255;
                }
            }
        }
    }

    return moved;
}

// ============================================================
//                VAT BUILDER
// ============================================================

static cv::Mat addVatRealistic(
    const cv::Mat& labelImg,
    double vatLevel = 1.00,
    int skinExclusionPx = 2,
    int vatCenterThresholdPx = 3,
    int organRingK = 19,
    int organRingIters = 4
) {
    cv::Mat out = labelImg.clone();
    vatLevel = clampDouble(vatLevel, 0.0, 1.0);

    cv::Mat known = isinMask(out, {AIR, BONE, MUSCLE, SKIN, FAT, VAT, SAT});
    cv::Mat organMask = maskNot(known);

    auto sd = computeDistFromOuterBoundary(out);
    cv::Mat solid = sd.solid;
    cv::Mat dist = sd.dist;

    cv::Mat allowed = maskAnd(solid, maskFloatGreaterEqual(dist, static_cast<float>(vatCenterThresholdPx)));
    allowed = maskAnd(allowed, maskNot(maskEq(out, BONE)));
    allowed = maskAnd(allowed, maskNot(maskEq(out, MUSCLE)));
    allowed = maskAnd(allowed, maskNot(maskEq(out, SKIN)));
    allowed = maskAnd(allowed, maskNot(organMask));

    cv::Mat fillableClasses = isinMask(out, {AIR, SAT, FAT, VAT});
    cv::Mat fillable = maskAnd(allowed, fillableClasses);
    if (cv::countNonZero(fillable) == 0) return out;

    if (cv::countNonZero(organMask) > 0) {
        cv::Mat dil = organMask.clone();
        for (int i = 0; i < std::max(1, organRingIters); ++i) {
            cv::dilate(dil, dil, makeKernel(organRingK), cv::Point(-1, -1), 1);
        }
        cv::Mat ring = maskAnd(maskAnd(dil, maskNot(organMask)), fillable);
        setWhere(out, ring, VAT);
    }

    std::vector<cv::Point> pts;
    cv::findNonZero(fillable, pts);

    cv::Mat dOrg;
    bool hasOrgans = cv::countNonZero(organMask) > 0;
    if (hasOrgans) {
        cv::Mat invOrg = maskNot(organMask);
        cv::distanceTransform(invOrg, dOrg, cv::DIST_L2, 3);
        dOrg.convertTo(dOrg, CV_32F);
    }

    std::vector<std::pair<float, cv::Point>> scored;
    scored.reserve(pts.size());
    for (const cv::Point& p : pts) {
        float score = dist.at<float>(p.y, p.x);
        if (hasOrgans) {
            float bonus = -dOrg.at<float>(p.y, p.x);
            score += 0.8f * bonus;
        }
        scored.push_back({score, p});
    }

    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int want = static_cast<int>(std::lround(vatLevel * static_cast<double>(scored.size())));
    if (!scored.empty()) {
        want = std::max(1, std::min(want, static_cast<int>(scored.size())));
        for (int i = 0; i < want; ++i) {
            const cv::Point& p = scored[i].second;
            out.at<uchar>(p.y, p.x) = VAT;
        }
    }

    cv::Mat nearSkin = maskAnd(solid, maskFloatLess(dist, static_cast<float>(skinExclusionPx)));
    cv::Mat organBuffer = cv::Mat::zeros(organMask.size(), CV_8U);
    if (hasOrgans) {
        cv::dilate(organMask, organBuffer, makeKernel(11), cv::Point(-1, -1), 1);
    }

    setWhere(out, maskAnd(maskAnd(nearSkin, maskEq(out, VAT)), maskNot(organBuffer)), SAT);
    setWhere(out, maskAnd(organBuffer, maskEq(out, SAT)), VAT);

    cv::Mat vatMask = maskEq(out, VAT);
    cv::morphologyEx(vatMask, vatMask, cv::MORPH_CLOSE, makeKernel(13), cv::Point(-1, -1), 1);
    cv::morphologyEx(vatMask, vatMask, cv::MORPH_OPEN, makeKernel(5), cv::Point(-1, -1), 1);

    cv::Mat canBeVat = solid.clone();
    canBeVat = maskAnd(canBeVat, maskNot(maskEq(out, BONE)));
    canBeVat = maskAnd(canBeVat, maskNot(maskEq(out, MUSCLE)));
    canBeVat = maskAnd(canBeVat, maskNot(maskEq(out, SKIN)));
    canBeVat = maskAnd(canBeVat, maskNot(organMask));

    setWhere(out, maskAnd(vatMask, canBeVat), VAT);

    setWhere(out, maskAnd(maskAnd(nearSkin, maskEq(out, VAT)), maskNot(organBuffer)), SAT);
    setWhere(out, maskAnd(organBuffer, maskEq(out, SAT)), VAT);

    return out;
}

// ============================================================
//                VAT-DRIVEN PRESSURE WARP
// ============================================================

static cv::Mat vatPressureWarpLabels(
    const cv::Mat& labelImg,
    double pushStrength = 36.0,
    double blurSigma = 22.0,
    double decay = 0.025,
    double musclePush = 0.75,
    double satPush = 0.95,
    double skinPush = 1.20
) {
    const int h = labelImg.rows;
    const int w = labelImg.cols;
    cv::Mat out = labelImg.clone();

    cv::Mat boneMask = maskEq(out, BONE);
    cv::Mat organMask = getKnownOrganMask(out);
    cv::Mat vatMask = maskEq(out, VAT);

    if (cv::countNonZero(vatMask) == 0) return out;

    double cx = 0.0;
    double cy = 0.0;

    std::vector<cv::Point> bonePts;
    cv::findNonZero(boneMask, bonePts);
    if (!bonePts.empty()) {
        for (const auto& p : bonePts) {
            cx += p.x;
            cy += p.y;
        }
        cx /= static_cast<double>(bonePts.size());
        cy /= static_cast<double>(bonePts.size());
    } else {
        cv::Mat notAir = maskNe(out, AIR);
        std::vector<cv::Point> pts;
        cv::findNonZero(notAir, pts);
        if (pts.empty()) return out;
        for (const auto& p : pts) {
            cx += p.x;
            cy += p.y;
        }
        cx /= static_cast<double>(pts.size());
        cy /= static_cast<double>(pts.size());
    }

    cv::Mat vatFloat;
    vatMask.convertTo(vatFloat, CV_32F, 1.0 / 255.0);

    cv::Mat pressure;
    cv::GaussianBlur(vatFloat, pressure, cv::Size(0, 0), blurSigma, blurSigma);
    double minVal, maxVal;
    cv::minMaxLoc(pressure, &minVal, &maxVal);
    if (maxVal > 0.0) pressure /= static_cast<float>(maxVal);

    cv::Mat invVat = maskEq(vatMask, 0);
    cv::Mat dFromVat;
    cv::distanceTransform(invVat, dFromVat, cv::DIST_L2, 3);
    dFromVat.convertTo(dFromVat, CV_32F);

    cv::Mat falloff(h, w, CV_32F);
    for (int y = 0; y < h; ++y) {
        const float* dRow = dFromVat.ptr<float>(y);
        float* fRow = falloff.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            fRow[x] = std::exp(static_cast<float>(-decay) * dRow[x]);
        }
    }
    pressure = pressure.mul(falloff);

    cv::Mat mapX(h, w, CV_32F);
    cv::Mat mapY(h, w, CV_32F);
    cv::Mat organDispX(h, w, CV_32F);
    cv::Mat organDispY(h, w, CV_32F);

    for (int y = 0; y < h; ++y) {
        float* mx = mapX.ptr<float>(y);
        float* my = mapY.ptr<float>(y);
        float* odx = organDispX.ptr<float>(y);
        float* ody = organDispY.ptr<float>(y);
        const float* pr = pressure.ptr<float>(y);
        const uchar* lbl = out.ptr<uchar>(y);
        const uchar* org = organMask.ptr<uchar>(y);

        for (int x = 0; x < w; ++x) {
            float dx = static_cast<float>(x - cx);
            float dy = static_cast<float>(y - cy);
            float r = std::sqrt(dx * dx + dy * dy) + 1e-6f;
            float ux = dx / r;
            float uy = dy / r;

            float tissueScale = 0.15f;
            if (lbl[x] == MUSCLE) tissueScale = static_cast<float>(musclePush);
            else if (lbl[x] == SAT) tissueScale = static_cast<float>(satPush);
            else if (lbl[x] == SKIN) tissueScale = static_cast<float>(skinPush);
            else if (lbl[x] == FAT) tissueScale = 1.0f;
            else if (lbl[x] == VAT) tissueScale = 0.40f;

            if (lbl[x] == AIR || lbl[x] == BONE || org[x] != 0) tissueScale = 0.0f;

            float disp = static_cast<float>(pushStrength) * pr[x] * tissueScale;

            mx[x] = static_cast<float>(x) - ux * disp;
            my[x] = static_cast<float>(y) - uy * disp;

            float organDisp = static_cast<float>(pushStrength) * pr[x] * 0.55f;
            odx[x] = ux * organDisp;
            ody[x] = uy * organDisp;
        }
    }

    cv::Mat warped;
    cv::remap(
        out,
        warped,
        mapX,
        mapY,
        cv::INTER_NEAREST,
        cv::BORDER_CONSTANT,
        cv::Scalar(AIR)
    );

    setWhere(warped, boneMask, BONE);
    setWhere(warped, maskAnd(maskEq(warped, BONE), maskNot(boneMask)), AIR);

    cv::Mat movedOrgans = cv::Mat::zeros(out.size(), CV_8U);

    std::set<uchar> organLabels;
    for (int y = 0; y < h; ++y) {
        const uchar* org = organMask.ptr<uchar>(y);
        const uchar* lbl = out.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
            if (org[x] != 0 && lbl[x] != 0) organLabels.insert(lbl[x]);
        }
    }

    for (uchar organLabel : organLabels) {
        cv::Mat thisMask = maskEq(out, organLabel);
        cv::Mat movedMask = translateComponents(thisMask, organDispX, organDispY);
        setWhere(movedOrgans, movedMask, organLabel);
    }

    setWhere(warped, organMask, AIR);
    setWhere(movedOrgans, boneMask, AIR);

    cv::Mat organPixels = maskNe(movedOrgans, 0);
    movedOrgans.copyTo(warped, organPixels);

    setWhere(warped, boneMask, BONE);
    return warped;
}

// ============================================================
//                SAT REBUILD FROM OUTER BODY
// ============================================================

static cv::Mat expandSatOutwardFromBody(const cv::Mat& labelImg, int satK = 21) {
    cv::Mat out = labelImg.clone();

    cv::Mat body = maskNe(out, AIR);
    body = largestFilledExternal(body);
    if (cv::countNonZero(body) == 0) return out;

    cv::Mat dil;
    cv::dilate(body, dil, makeKernel(satK), cv::Point(-1, -1), 1);

    cv::Mat newRing = maskAnd(dil, maskEq(body, 0));
    setWhere(out, newRing, SAT);
    return out;
}

// ============================================================
//                OUTER CONTOUR SMOOTHING
// ============================================================

static cv::Mat smoothOuterContour(const cv::Mat& labelImg, int smoothK = 27, int satBandK = 17) {
    cv::Mat out = labelImg.clone();

    cv::Mat body = maskNe(out, AIR);
    cv::morphologyEx(body, body, cv::MORPH_CLOSE, makeKernel(smoothK), cv::Point(-1, -1), 2);
    cv::morphologyEx(body, body, cv::MORPH_OPEN, makeKernel(smoothK), cv::Point(-1, -1), 1);
    cv::GaussianBlur(body, body, cv::Size(0, 0), 5, 5);
    cv::threshold(body, body, 127, 255, cv::THRESH_BINARY);
    body = largestFilledExternal(body);

    if (cv::countNonZero(body) == 0) return out;

    cv::Mat bodyBool = body;
    setWhere(out, maskEq(bodyBool, 0), AIR);
    setWhere(out, maskEq(out, SKIN), AIR);

    cv::Mat eroded;
    cv::erode(body, eroded, makeKernel(satBandK), cv::Point(-1, -1), 1);
    cv::Mat satBand = maskAnd(bodyBool, maskEq(eroded, 0));

    cv::Mat protectedMask = maskOr(maskOr(maskEq(out, BONE), maskEq(out, MUSCLE)), maskEq(out, VAT));
    setWhere(out, maskAnd(satBand, maskNot(protectedMask)), SAT);

    cv::Mat organMask = getKnownOrganMask(out);
    if (cv::countNonZero(organMask) > 0) {
        cv::Mat organBuffer;
        cv::dilate(organMask, organBuffer, makeKernel(11), cv::Point(-1, -1), 1);
        setWhere(out, maskAnd(organBuffer, maskEq(out, SAT)), VAT);
    }

    out = fillAnyInternalAirWithVat(out);
    out = rebuildSkinOuterOnly(out);

    return out;
}

// ============================================================
//                COLOURISATION
// ============================================================

static cv::Mat colouriseSlice(const cv::Mat& graySlice) {
    cv::Mat colour(graySlice.rows, graySlice.cols, CV_8UC3, cv::Scalar(COL_OTHER));

    colour.setTo(cv::Scalar(COL_AIR), maskEq(graySlice, AIR));
    colour.setTo(cv::Scalar(COL_BONE), maskEq(graySlice, BONE));
    colour.setTo(cv::Scalar(COL_MUSCLE), maskEq(graySlice, MUSCLE));
    colour.setTo(cv::Scalar(COL_SKIN), maskEq(graySlice, SKIN));
    colour.setTo(cv::Scalar(COL_VAT), maskEq(graySlice, VAT));
    colour.setTo(cv::Scalar(COL_SAT), maskEq(graySlice, SAT));
    colour.setTo(cv::Scalar(COL_LEGACY_FAT), maskEq(graySlice, FAT));

    return colour;
}

// ============================================================
//                DISPLAY HELPERS
// ============================================================

static cv::Mat drawLegendTopRight(const cv::Mat& imgBgr, int margin = 16) {
    cv::Mat out = imgBgr.clone();

    struct Item {
        std::string name;
        cv::Vec3b col;
    };

    std::vector<Item> items = {
        {"VAT", COL_VAT},
        {"SAT", COL_SAT},
        {"Muscle", COL_MUSCLE},
        {"Bone", COL_BONE},
        {"Skin", COL_SKIN},
        {"Air", COL_AIR},
        {"Organs/Other", COL_OTHER},
    };

    int dy = 26;
    int swatch = 18;
    int textXPad = 26;
    int boxW = 240;
    int boxH = 12 + dy * static_cast<int>(items.size());

    int h = out.rows;
    int w = out.cols;
    int xBox = w - boxW - margin;
    int yBox = margin;

    cv::rectangle(out, cv::Rect(xBox, yBox, boxW, boxH), cv::Scalar(30, 30, 30), cv::FILLED);

    int x0 = xBox + 16;
    int y0 = yBox + 16;

    for (size_t i = 0; i < items.size(); ++i) {
        int y = y0 + static_cast<int>(i) * dy;
        cv::rectangle(out, cv::Rect(x0, y, swatch, swatch), cv::Scalar(items[i].col), cv::FILLED);
        cv::putText(
            out,
            items[i].name,
            cv::Point(x0 + textXPad, y + 14),
            cv::FONT_HERSHEY_SIMPLEX,
            0.75,
            cv::Scalar(255, 255, 255),
            2,
            cv::LINE_AA
        );
    }

    return out;
}

static cv::Mat centerBodyOnCanvas(
    const cv::Mat& imgBgr,
    const cv::Mat& bodyMask,
    int canvasSize = 1080,
    double zoom = 1.0,
    int minBorder = 30
) {
    std::vector<cv::Point> pts;
    cv::findNonZero(bodyMask, pts);

    if (pts.empty()) {
        cv::Mat canvas(canvasSize, canvasSize, CV_8UC3, cv::Scalar(0, 0, 0));
        int h = imgBgr.rows;
        int w = imgBgr.cols;
        int y0 = (canvasSize - h) / 2;
        int x0 = (canvasSize - w) / 2;
        imgBgr.copyTo(canvas(cv::Rect(x0, y0, w, h)));
        return canvas;
    }

    cv::Rect bbox = cv::boundingRect(pts);
    cv::Mat crop = imgBgr(bbox).clone();

    int newW = std::max(1, static_cast<int>(std::lround(crop.cols * zoom)));
    int newH = std::max(1, static_cast<int>(std::lround(crop.rows * zoom)));
    cv::resize(crop, crop, cv::Size(newW, newH), 0, 0, cv::INTER_NEAREST);

    int canvasH = std::max(canvasSize, crop.rows + 2 * minBorder);
    int canvasW = std::max(canvasSize, crop.cols + 2 * minBorder);

    cv::Mat canvas(canvasH, canvasW, CV_8UC3, cv::Scalar(0, 0, 0));
    int y0 = (canvasH - crop.rows) / 2;
    int x0 = (canvasW - crop.cols) / 2;
    crop.copyTo(canvas(cv::Rect(x0, y0, crop.cols, crop.rows)));

    return canvas;
}

static cv::Mat prepareDisplayImage(
    const cv::Mat& labelImg,
    int targetSize = 1000,
    int canvasSize = 1080,
    double zoom = 1.0
) {
    cv::Mat colour = colouriseSlice(labelImg);
    cv::Mat bodyMask = maskNe(labelImg, AIR);

    cv::resize(colour, colour, cv::Size(targetSize, targetSize), 0, 0, cv::INTER_NEAREST);
    cv::resize(bodyMask, bodyMask, cv::Size(targetSize, targetSize), 0, 0, cv::INTER_NEAREST);

    cv::Mat display = centerBodyOnCanvas(colour, bodyMask, canvasSize, zoom, 30);
    display = drawLegendTopRight(display, 16);
    return display;
}

// ============================================================
//        ONE PIPELINE: VAT GROWS, THEN PUSHES OUTWARD
// ============================================================

static cv::Mat transformSliceVatPush(
    const cv::Mat& img,
    double vatLevel = 1.00,
    double pushStrength = 100.0,
    double blurSigma = 22.0,
    double decay = 0.025,
    int satK = 21
) {
    cv::Mat out = img.clone();

    out = fillAnyInternalAirWithVat(out);

    out = addVatRealistic(
        out,
        vatLevel,
        2,
        3,
        19,
        4
    );

    out = vatPressureWarpLabels(
        out,
        pushStrength,
        blurSigma,
        decay,
        0.75,
        0.95,
        1.20
    );

    out = expandSatOutwardFromBody(out, satK);

    out = fillAnyInternalAirWithVat(out);
    out = smoothOuterContour(out, 27, 17);
    out = rebuildSkinOuterOnly(out);

    return out;
}

// ============================================================
//                RUN ONE SLICE
// ============================================================

static void processOneSlice(const fs::path& pgmMod, const fs::path& results, int layerIdx = 600) {
    cv::Mat before = loadLayer(pgmMod, layerIdx);

    cv::Mat after = transformSliceVatPush(
        before,
        1.00,
        100.0,
        22.0,
        0.025,
        21
    );

    char beforeName[64];
    char afterName[64];
    std::snprintf(beforeName, sizeof(beforeName), "layer_%04d_before.png", layerIdx);
    std::snprintf(afterName, sizeof(afterName), "layer_%04d_after.png", layerIdx);

    fs::path beforePng = results / beforeName;
    fs::path afterPng = results / afterName;

    cv::Mat beforeColour = colouriseSlice(before);
    cv::Mat afterColour = colouriseSlice(after);

    cv::imwrite(beforePng.string(), beforeColour);
    cv::imwrite(afterPng.string(), afterColour);

    cv::Mat b = prepareDisplayImage(before, 1000, 1080, 1.00);
    cv::Mat a = prepareDisplayImage(after, 1000, 1080, 1.22);

    std::string winBefore = "BEFORE layer " + std::to_string(layerIdx);
    std::string winAfter = "AFTER layer " + std::to_string(layerIdx);

    cv::namedWindow(winBefore, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::namedWindow(winAfter, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);

    cv::resizeWindow(winBefore, b.cols, b.rows);
    cv::resizeWindow(winAfter, a.cols, a.rows);

    cv::imshow(winBefore, b);
    cv::imshow(winAfter, a);

    cv::waitKey(0);
    cv::destroyAllWindows();

    std::cout << "Saved:\n";
    std::cout << "  " << beforePng.string() << "\n";
    std::cout << "  " << afterPng.string() << "\n";
}

int main(int argc, char** argv) {
    try {
        fs::path baseDir = fs::current_path();

        // possible for a compiled binary. If argv[0] is resolvable, use its parent.
        if (argc > 0) {
            fs::path exePath = fs::absolute(argv[0]);
            if (exePath.has_parent_path()) baseDir = exePath.parent_path();
        }

        fs::path pgmMod = baseDir / "pgmmod";
        fs::path results = baseDir / "results";
        fs::create_directories(results);

        int layer = 600;
        if (argc >= 2) {
            layer = std::stoi(argv[1]);
        }

        processOneSlice(pgmMod, results, layer);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
