import XCTest
@testable import OVM3DCore

final class TrackerTests: XCTestCase {
    private func detection(
        x: Double = 10,
        y: Double = 10,
        size: Double = 40,
        confidence: Double = 0.9,
        label: String = "cup"
    ) -> DetectionInput {
        DetectionInput(
            box: BoundingBox(x1: x, y1: y, x2: x + size, y2: y + size),
            confidence: confidence,
            label: label
        )
    }

    func testTrackKeepsIDAcrossFrames() {
        let tracker = IoUTracker()
        let first = tracker.update([detection()])
        let second = tracker.update([detection(x: 11)])
        XCTAssertEqual(first.count, 1)
        XCTAssertEqual(second.count, 1)
        XCTAssertEqual(first[0].trackID, second[0].trackID)
    }

    func testTwoSeparatedObjectsReceiveDistinctIDs() {
        let tracker = IoUTracker()
        let tracks = tracker.update([
            detection(x: 10),
            detection(x: 200, label: "phone"),
        ])
        XCTAssertEqual(tracks.map(\.trackID), [1, 2])
        XCTAssertEqual(tracks.map(\.label), ["cup", "phone"])
    }

    func testLowConfidenceDetectionRecoversExistingTrack() {
        let tracker = IoUTracker()
        let first = tracker.update([detection(confidence: 0.9)])
        let second = tracker.update([detection(confidence: 0.15)])
        XCTAssertEqual(first.count, 1)
        XCTAssertEqual(second.count, 1)
        XCTAssertEqual(first[0].trackID, second[0].trackID)
        assertClose(second[0].confidence, 0.15)
    }

    func testBelowLowThresholdIsIgnored() {
        let tracker = IoUTracker()
        _ = tracker.update([detection()])
        let tracks = tracker.update([detection(confidence: 0.05)])
        XCTAssertTrue(tracks.isEmpty)
    }

    func testNoOverlapStartsNewID() {
        let tracker = IoUTracker()
        let first = tracker.update([detection()])
        let second = tracker.update([detection(x: 200)])
        XCTAssertEqual(first[0].trackID, 1)
        XCTAssertEqual(second[0].trackID, 2)
    }

    func testDifferentLabelDoesNotStealTrack() {
        let tracker = IoUTracker()
        let first = tracker.update([detection()])
        let second = tracker.update([detection(label: "phone")])
        XCTAssertEqual(first[0].trackID, 1)
        XCTAssertEqual(second[0].trackID, 2)
        XCTAssertEqual(second[0].label, "phone")
    }

    func testLostTrackIsRecoveredWithinThirtyFrames() {
        let tracker = IoUTracker()
        let first = tracker.update([detection()])
        for _ in 0..<10 {
            _ = tracker.update([])
        }
        let recovered = tracker.update([detection()])
        XCTAssertEqual(recovered.count, 1)
        XCTAssertEqual(recovered[0].trackID, first[0].trackID)
    }

    func testTrackExpiresAfterThirtyLostFrames() {
        let tracker = IoUTracker()
        _ = tracker.update([detection()])
        for _ in 0..<31 {
            _ = tracker.update([])
        }
        let newTrack = tracker.update([detection()])
        XCTAssertEqual(newTrack.count, 1)
        XCTAssertEqual(newTrack[0].trackID, 2)
    }

    func testResetRestartsIdentifiers() {
        let tracker = IoUTracker()
        _ = tracker.update([detection()])
        tracker.reset()
        let tracks = tracker.update([detection()])
        XCTAssertEqual(tracks[0].trackID, 1)
    }

    func testConfirmationHitsSuppressBrandNewTracks() {
        let parameters = TrackerParameters(confirmAfterHits: 2)
        let tracker = IoUTracker(parameters: parameters)
        XCTAssertTrue(tracker.update([detection()]).isEmpty)
        let second = tracker.update([detection()])
        XCTAssertEqual(second.count, 1)
    }

    func testInvalidBoxesAreIgnored() {
        let tracker = IoUTracker()
        let invalid = DetectionInput(
            box: BoundingBox(x1: 10, y1: 10, x2: 10, y2: 20),
            confidence: 0.9,
            label: "cup"
        )
        XCTAssertTrue(tracker.update([invalid]).isEmpty)
    }
}
