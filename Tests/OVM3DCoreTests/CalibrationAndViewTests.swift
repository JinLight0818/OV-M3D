import XCTest
@testable import OVM3DCore

final class CalibrationTests: XCTestCase {
    func testMedianScaleFromThreeSamples() throws {
        let scale = try XCTUnwrap(
            ScaleCalibration.scale(from: [
                CalibrationSample(predictedDepthM: 2, trueDistanceM: 3),
                CalibrationSample(predictedDepthM: 1, trueDistanceM: 1.2),
                CalibrationSample(predictedDepthM: 4, trueDistanceM: 6),
            ])
        )
        assertClose(scale, 1.5)
    }

    func testMedianOfEvenCountAveragesMiddleRatios() throws {
        let scale = try XCTUnwrap(
            ScaleCalibration.scale(from: [
                CalibrationSample(predictedDepthM: 1, trueDistanceM: 1),
                CalibrationSample(predictedDepthM: 1, trueDistanceM: 2),
            ])
        )
        assertClose(scale, 1.5)
    }

    func testInvalidSamplesAreIgnored() throws {
        let scale = try XCTUnwrap(
            ScaleCalibration.scale(from: [
                CalibrationSample(predictedDepthM: 0, trueDistanceM: 1),
                CalibrationSample(predictedDepthM: 1, trueDistanceM: -2),
                CalibrationSample(predictedDepthM: .nan, trueDistanceM: 1),
                CalibrationSample(predictedDepthM: 2, trueDistanceM: 3),
            ])
        )
        assertClose(scale, 1.5)
    }

    func testNoValidSamplesReturnsNil() {
        XCTAssertNil(
            ScaleCalibration.scale(from: [
                CalibrationSample(predictedDepthM: 0, trueDistanceM: 1),
            ])
        )
        XCTAssertNil(ScaleCalibration.scale(from: []))
    }

    func testScaleApplicationRejectsInvalidNumbers() throws {
        assertClose(try XCTUnwrap(ScaleCalibration.apply(scale: 1.5, to: 2)), 3)
        XCTAssertNil(ScaleCalibration.apply(scale: 0, to: 2))
        XCTAssertNil(ScaleCalibration.apply(scale: 1.5, to: 0))
    }

    func testCalibrationKeyIncludesDeviceAndResolution() {
        let key = CalibrationKey.make(
            deviceModel: "iPhone 15 Pro",
            imageSize: PixelSize(width: 1920, height: 1440)
        )
        XCTAssertEqual(
            key,
            "mn.ovm3d.calibration.mono.iPhone_15_Pro.1920x1440"
        )
    }

    func testCalibrationProfileRoundTrips() throws {
        let profile = CalibrationProfile(
            deviceKey: "mn.ovm3d.calibration.mono.test.640x480",
            scale: 1.23,
            sampleCount: 4,
            updatedAtUTC: "2026-12-10T00:00:00Z"
        )
        let data = try JSONCoding.data(profile)
        let decoded = try JSONDecoder().decode(CalibrationProfile.self, from: data)
        XCTAssertEqual(decoded, profile)
        let raw = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertTrue(raw.contains("\"device_key\""))
    }
}

final class ViewTransformTests: XCTestCase {
    func testPortraitAspectFillCropsSides() throws {
        let mapper = try AspectFillMapper(
            viewSize: PixelSize(width: 390, height: 844),
            imageSize: PixelSize(width: 1080, height: 1920)
        )
        assertClose(mapper.scale, 844.0 / 1920.0)
        assertClose(mapper.displayedImageRect.x1, (390 - 1080 * 844.0 / 1920.0) / 2)
        let centre = mapper.viewPoint(fromImage: PixelPoint(x: 540, y: 960))
        assertClose(centre.x, 195)
        assertClose(centre.y, 422)
    }

    func testAspectFillViewToImageRoundTrip() throws {
        let mapper = try AspectFillMapper(
            viewSize: PixelSize(width: 390, height: 844),
            imageSize: PixelSize(width: 1080, height: 1920)
        )
        let viewPoint = PixelPoint(x: 120, y: 400)
        let image = try XCTUnwrap(mapper.imagePoint(fromView: viewPoint))
        let back = mapper.viewPoint(fromImage: image)
        assertClose(back.x, viewPoint.x)
        assertClose(back.y, viewPoint.y)
    }

    func testLandscapeAspectFillCropsTopAndBottom() throws {
        let mapper = try AspectFillMapper(
            viewSize: PixelSize(width: 844, height: 390),
            imageSize: PixelSize(width: 1920, height: 1080)
        )
        assertClose(mapper.scale, 844.0 / 1920.0)
        XCTAssertLessThan(mapper.displayedImageRect.y1, 0)
        let image = mapper.imageBox(
            fromView: BoundingBox(x1: 0, y1: 0, x2: 844, y2: 390)
        )
        assertClose(image.width, 1920)
        XCTAssertLessThan(image.height, 1080)
        XCTAssertGreaterThan(mapper.displayedImageRect.height, 390)
    }

    func testTapOutsideImageReturnsNil() throws {
        let mapper = try AspectFillMapper(
            viewSize: PixelSize(width: 100, height: 100),
            imageSize: PixelSize(width: 200, height: 100)
        )
        XCTAssertNil(mapper.imagePoint(fromView: PixelPoint(x: -10, y: 50)))
        XCTAssertNil(mapper.imagePoint(fromView: PixelPoint(x: 50, y: 150)))
    }

    func testDepthColorMapIsTransparentForInvalidDepth() {
        let clear = DepthColorMap.color(depth: .nan)
        XCTAssertEqual(clear.a, 0)
        XCTAssertEqual(DepthColorMap.color(depth: 0).a, 0)
        XCTAssertEqual(DepthColorMap.color(depth: 1).a, 255)
        let bytes = DepthColorMap.rgbaBytes(
            for: try! DepthMap(width: 2, height: 1, values: [1, .nan])
        )
        XCTAssertEqual(bytes.count, 8)
        XCTAssertEqual(bytes[3], 255)
        XCTAssertEqual(bytes[7], 0)
    }
}

final class MultiPointCalibrationTests: XCTestCase {
    private func sample(_ raw: Double, scale: Double = 1.2, shift: Double = 0.05) -> CalibrationSample {
        CalibrationSample(predictedDepthM: raw, trueDistanceM: scale * raw + shift)
    }

    func testAffineRecoversKnownLine() throws {
        let fit = try XCTUnwrap(
            MultiPointScaleCalibration.affine(
                from: [0.5, 0.8, 1.2, 1.7, 2.2].map { sample($0) }
            )
        )
        assertClose(fit.a, 1.2, accuracy: 1e-9)
        assertClose(fit.b, 0.05, accuracy: 1e-9)
    }

    func testCalibrationChoosesAffineOnlyWhenValidationImproves() throws {
        let train = [0.5, 0.8, 1.2, 1.7, 2.2].map { sample($0) }
        let validation = [0.6, 1.0, 1.5].map { sample($0) }
        let affine = try XCTUnwrap(
            MultiPointScaleCalibration.calibrate(train: train, validation: validation)
        )
        XCTAssertEqual(affine.model, "affine")
        XCTAssertLessThan(affine.validation.rmseM, 1e-9)
        XCTAssertEqual(affine.validation.count, 3)

        let pure = [0.5, 1.0, 1.5, 2.0].map {
            CalibrationSample(predictedDepthM: $0, trueDistanceM: 1.2 * $0)
        }
        let pureValidation = [0.8, 1.2, 1.8].map {
            CalibrationSample(predictedDepthM: $0, trueDistanceM: 1.2 * $0)
        }
        let scale = try XCTUnwrap(
            MultiPointScaleCalibration.calibrate(train: pure, validation: pureValidation)
        )
        XCTAssertEqual(scale.model, "scale")
        assertClose(scale.fit.a, 1.2, accuracy: 1e-9)
        XCTAssertEqual(scale.fit.b, 0)
    }

    func testCalibrationRejectsInsufficientValidation() {
        let train = [0.5, 0.8, 1.2].map { sample($0) }
        XCTAssertNil(
            MultiPointScaleCalibration.calibrate(
                train: train,
                validation: [sample(1.0), sample(1.5)]
            )
        )
    }
}
