/**
 * opencv2/aruco.hpp — compatibility shim for FAST-Calib with OpenCV >= 4.7
 *
 * In OpenCV 4.7+ the ArUco module moved from contrib into objdetect and the
 * API shifted from Ptr-based to value-based types.  NVIDIA's JetPack build
 * does not ship the old "aruco.hpp" backward-compat header.
 *
 * This shim (in the package's own include/ directory, searched before system
 * paths) provides:
 *   • Includes of the new objdetect sub-headers
 *   • Inline wrappers for free functions that were deprecated / removed so
 *     that the original FAST-Calib source can compile with minimal changes.
 *
 * Changes still required in qr_detect.hpp (cannot be fixed here):
 *   • cv::Ptr<Dictionary> dictionary_  →  cv::aruco::Dictionary dictionary_
 *   • DetectorParameters::create()     →  DetectorParameters()  (value)
 *   • parameters->…                   →  parameters.…
 *   • Board constructor *dictionary_  →  dictionary_  (no dereference)
 */

#pragma once

#include <opencv2/objdetect/aruco_board.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace cv {
namespace aruco {

// ── drawAxis ────────────────────────────────────────────────────────────────
// Removed in OpenCV 4.7+; cv::drawFrameAxes() is the replacement.
CV_INLINE void drawAxis(InputOutputArray image,
                        InputArray cameraMatrix,
                        InputArray distCoeffs,
                        InputArray rvec,
                        InputArray tvec,
                        float length)
{
    cv::drawFrameAxes(image, cameraMatrix, distCoeffs, rvec, tvec, length);
}

// ── detectMarkers ───────────────────────────────────────────────────────────
// Old free function replaced by ArucoDetector::detectMarkers().
// Takes value types (Dictionary, DetectorParameters) as in OpenCV 4.7+ API.
CV_INLINE void detectMarkers(InputArray image,
                              const Dictionary &dictionary,
                              OutputArrayOfArrays corners,
                              OutputArray ids,
                              const DetectorParameters &parameters = DetectorParameters(),
                              OutputArrayOfArrays rejectedImgPoints = noArray())
{
    ArucoDetector detector(dictionary, parameters);
    detector.detectMarkers(image, corners, ids, rejectedImgPoints);
}

// ── estimatePoseSingleMarkers ────────────────────────────────────────────────
// Deprecated free function: computes per-marker pose via solvePnP.
CV_INLINE void estimatePoseSingleMarkers(InputArrayOfArrays corners,
                                          float markerLength,
                                          InputArray cameraMatrix,
                                          InputArray distCoeffs,
                                          OutputArray rvecs,
                                          OutputArray tvecs,
                                          OutputArray /*objPoints*/ = noArray())
{
    // Standard marker object points (Z=0 plane, centred at origin)
    const std::vector<Point3f> pts = {
        {-markerLength * 0.5f,  markerLength * 0.5f, 0.f},
        { markerLength * 0.5f,  markerLength * 0.5f, 0.f},
        { markerLength * 0.5f, -markerLength * 0.5f, 0.f},
        {-markerLength * 0.5f, -markerLength * 0.5f, 0.f}
    };
    int n = static_cast<int>(corners.total());
    std::vector<Vec3d> rv(n), tv(n);
    for (int i = 0; i < n; ++i)
        solvePnP(pts, corners.getMat(i), cameraMatrix, distCoeffs, rv[i], tv[i]);
    Mat(rv).copyTo(rvecs);
    Mat(tv).copyTo(tvecs);
}

// ── estimatePoseBoard ────────────────────────────────────────────────────────
// Deprecated free function: uses Board::matchImagePoints + solvePnP.
CV_INLINE bool estimatePoseBoard(InputArrayOfArrays corners,
                                  InputArray ids,
                                  const Ptr<Board> &board,
                                  InputArray cameraMatrix,
                                  InputArray distCoeffs,
                                  InputOutputArray rvec,
                                  InputOutputArray tvec,
                                  bool useExtrinsicGuess = false)
{
    std::vector<Point3f> objPoints;
    std::vector<Point2f> imgPoints;
    board->matchImagePoints(corners, ids, objPoints, imgPoints);
    if (objPoints.size() < 4)
        return false;
    solvePnP(objPoints, imgPoints, cameraMatrix, distCoeffs, rvec, tvec, useExtrinsicGuess);
    return true;
}

} // namespace aruco
} // namespace cv
