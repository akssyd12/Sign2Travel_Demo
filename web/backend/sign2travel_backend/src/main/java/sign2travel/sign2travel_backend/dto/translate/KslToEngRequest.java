package sign2travel.sign2travel_backend.dto.translate;

import java.util.List;

public class KslToEngRequest {

    private String sessionId;
    // [frame][landmark][x,y,z] 라고 가정 (AI팀이랑 확정 예정)
    private List<List<List<Double>>> keypoints;
    private Integer fps;

    public KslToEngRequest() {}

    public String getSessionId() { return sessionId; }
    public void setSessionId(String sessionId) { this.sessionId = sessionId; }

    public List<List<List<Double>>> getKeypoints() { return keypoints; }
    public void setKeypoints(List<List<List<Double>>> keypoints) { this.keypoints = keypoints; }

    public Integer getFps() { return fps; }
    public void setFps(Integer fps) { this.fps = fps; }
}
