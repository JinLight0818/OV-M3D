import XCTest
@testable import OVM3DCore

final class MeasurementTests: XCTestCase {
    func testRulerHandComputedDistanceAndDeltas() throws {
        let depth = try makeDepth(width: 100, height: 100, value: 2)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let ruler = try XCTUnwrap(
            RulerMath.measure(
                depth: depth,
                a: PixelPoint(x: 40, y: 50),
                b: PixelPoint(x: 60, y: 50),
                intrinsics: k,
                frameIndex: 4
            )
        )
        XCTAssertEqual(ruler.frameIndex, 4)
        assertClose(ruler.pair.a.point.x, -0.2)
        assertClose(ruler.pair.b.point.x, 0.2)
        assertClose(ruler.pair.distanceM, 0.4)
        assertClose(ruler.pair.deltaX, 0.4)
        assertClose(ruler.pair.deltaY, 0)
        assertClose(ruler.pair.deltaZ, 0)
    }

    func testRulerUsesEachEndpointDepth() throws {
        var values = [Float](repeating: 2, count: 100 * 100)
        for y in 0..<100 {
            for x in 50..<100 {
                values[y * 100 + x] = 4
            }
        }
        let depth = try makeDepth(width: 100, height: 100, values: values)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let ruler = try XCTUnwrap(
            RulerMath.measure(
                depth: depth,
                a: PixelPoint(x: 25, y: 25),
                b: PixelPoint(x: 75, y: 75),
                intrinsics: k
            )
        )
        assertClose(ruler.pair.a.point.z, 2)
        assertClose(ruler.pair.b.point.z, 4)
        XCTAssertGreaterThan(ruler.pair.distanceM, 2)
    }

    func testRulerRejectsInsufficientOrOutOfBoundsDepth() throws {
        let empty = try makeDepth(width: 10, height: 10, value: 0)
        let k = try makeIntrinsics()
        XCTAssertNil(
            RulerMath.measure(
                depth: empty,
                a: PixelPoint(x: 5, y: 5),
                b: PixelPoint(x: 6, y: 6),
                intrinsics: k
            )
        )
        let valid = try makeDepth(width: 10, height: 10, value: 2)
        XCTAssertNil(
            RulerMath.measure(
                depth: valid,
                a: PixelPoint(x: -1, y: 5),
                b: PixelPoint(x: 6, y: 6),
                intrinsics: k
            )
        )
    }

    func testPairwiseDistancesUseAllObjectsInIDOrder() {
        let first = ObjectMeasurement(
            trackID: 2,
            label: "cup",
            confidence: 0.9,
            box: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10),
            geometry: ObjectGeometry(
                x: 0,
                y: 0,
                z: 1,
                distanceM: 1,
                widthCM: 10,
                heightCM: 10
            )
        )
        let second = ObjectMeasurement(
            trackID: 1,
            label: "phone",
            confidence: 0.8,
            box: BoundingBox(x1: 20, y1: 0, x2: 30, y2: 10),
            geometry: ObjectGeometry(
                x: 0.3,
                y: 0,
                z: 1,
                distanceM: 1.044,
                widthCM: 10,
                heightCM: 10
            )
        )
        let pair = PairMath.pairs(from: [first, second])[0]
        XCTAssertEqual(pair.ids, [1, 2])
        assertClose(pair.distanceM, 0.3)
        XCTAssertTrue(pair.isNear)
    }

    func testProximityThresholdIsStrictlyThirtyCentimetres() {
        let a = ObjectMeasurement(
            trackID: 1,
            label: "a",
            confidence: 1,
            box: BoundingBox(x1: 0, y1: 0, x2: 1, y2: 1),
            geometry: ObjectGeometry(
                x: 0,
                y: 0,
                z: 0.3,
                distanceM: 0.3,
                widthCM: 1,
                heightCM: 1
            )
        )
        let b = ObjectMeasurement(
            trackID: 2,
            label: "b",
            confidence: 1,
            box: BoundingBox(x1: 2, y1: 0, x2: 3, y2: 1),
            geometry: ObjectGeometry(
                x: 0,
                y: 0,
                z: 0.6,
                distanceM: 0.6,
                widthCM: 1,
                heightCM: 1
            )
        )
        let pair = PairMath.pairs(from: [a, b])[0]
        assertClose(pair.distanceM, 0.3)
        XCTAssertTrue(pair.isNear)

        var farther = b
        farther.geometry.x = 0.001
        XCTAssertFalse(PairMath.pairs(from: [a, farther])[0].isNear)
    }
}

final class TrackSmootherTests: XCTestCase {
    private func geometry(
        x: Double = 0,
        y: Double = 0,
        z: Double = 2,
        width: Double = 10,
        height: Double = 10
    ) -> ObjectGeometry {
        ObjectGeometry(
            x: x,
            y: y,
            z: z,
            distanceM: Vector3(x: x, y: y, z: z).magnitude,
            widthCM: width,
            heightCM: height
        )
    }

    func testEMAConvergesWithConfiguredAlpha() {
        let parameters = SmoothingParameters(
            alpha: 0.5,
            maximumJumpMeters: 10,
            maximumDepthRelativeJump: 10,
            maximumDimensionRelativeJump: 10
        )
        let smoother = TrackSmoother(parameters: parameters)
        let first = smoother.update(trackID: 1, measurement: geometry(z: 1), sourceID: "monocular")
        assertClose(first.z, 1)
        let second = smoother.update(trackID: 1, measurement: geometry(z: 3), sourceID: "monocular")
        assertClose(second.z, 2)
        let third = smoother.update(trackID: 1, measurement: geometry(z: 3), sourceID: "monocular")
        assertClose(third.z, 2.5)
    }

    func testEMAAlsoSmoothsVisibleDimensions() {
        let parameters = SmoothingParameters(
            alpha: 0.25,
            maximumJumpMeters: 10,
            maximumDepthRelativeJump: 10,
            maximumDimensionRelativeJump: 10
        )
        let smoother = TrackSmoother(parameters: parameters)
        _ = smoother.update(
            trackID: 1,
            measurement: geometry(width: 10, height: 20),
            sourceID: "monocular"
        )
        let output = smoother.update(
            trackID: 1,
            measurement: geometry(width: 18, height: 24),
            sourceID: "monocular"
        )
        assertClose(output.widthCM, 12)
        assertClose(output.heightCM, 21)
    }

    func testDepthJumpDiscardsHistory() {
        let parameters = SmoothingParameters(
            alpha: 0.5,
            maximumJumpMeters: 10,
            maximumDepthRelativeJump: 0.25,
            maximumDimensionRelativeJump: 10
        )
        let smoother = TrackSmoother(parameters: parameters)
        _ = smoother.update(trackID: 1, measurement: geometry(z: 1), sourceID: "monocular")
        let output = smoother.update(trackID: 1, measurement: geometry(z: 3), sourceID: "monocular")
        assertClose(output.z, 3)
    }

    func testSourceChangeClearsEveryTrack() {
        let smoother = TrackSmoother(
            parameters: SmoothingParameters(
                alpha: 0.5,
                maximumJumpMeters: 10,
                maximumDepthRelativeJump: 10,
                maximumDimensionRelativeJump: 10
            )
        )
        _ = smoother.update(trackID: 1, measurement: geometry(z: 1), sourceID: "monocular")
        let output = smoother.update(trackID: 1, measurement: geometry(z: 3), sourceID: "mono")
        assertClose(output.z, 3)
        XCTAssertEqual(smoother.liveTrackIDs, [1])
    }

    func testRetainAndReset() {
        let smoother = TrackSmoother()
        _ = smoother.update(trackID: 1, measurement: geometry(), sourceID: "monocular")
        _ = smoother.update(trackID: 2, measurement: geometry(), sourceID: "monocular")
        smoother.retain(liveTrackIDs: [2])
        XCTAssertEqual(smoother.liveTrackIDs, [2])
        smoother.reset()
        XCTAssertTrue(smoother.liveTrackIDs.isEmpty)
    }
}
