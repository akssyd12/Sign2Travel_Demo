package sign2travel.sign2travel_backend.dto.response;

public class ResolvedSignDto {

    private String gloss;
    private SkeletonDto skeleton;

    public String getGloss() {
        return gloss;
    }

    public void setGloss(String gloss) {
        this.gloss = gloss;
    }

    public SkeletonDto getSkeleton() {
        return skeleton;
    }

    public void setSkeleton(SkeletonDto skeleton) {
        this.skeleton = skeleton;
    }
}
