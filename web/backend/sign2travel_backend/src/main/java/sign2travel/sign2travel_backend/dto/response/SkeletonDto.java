package sign2travel.sign2travel_backend.dto.response;

import java.util.List;

public class SkeletonDto {

    private int fps;
    private int numFrames;
    // keypoints[frameIndex][jointIndex]
    private List<List<KeypointDto>> keypoints;

    public int getFps() {
        return fps;
    }

    public void setFps(int fps) {
        this.fps = fps;
    }

    public int getNumFrames() {
        return numFrames;
    }

    public void setNumFrames(int numFrames) {
        this.numFrames = numFrames;
    }

    public List<List<KeypointDto>> getKeypoints() {
        return keypoints;
    }

    public void setKeypoints(List<List<KeypointDto>> keypoints) {
        this.keypoints = keypoints;
    }
}
