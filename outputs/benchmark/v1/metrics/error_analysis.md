# Error Analysis — `mapbd_v5_learned_loo.jsonl`

Total rows: 200

## Confusion by bias_type

| bias_type | TP | FP | FN | TN | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cognitive-bias | 6 | 5 | 2 | 3 | 0.545 | 0.750 | 0.632 |
| fake-news | 9 | 7 | 3 | 5 | 0.562 | 0.750 | 0.643 |
| gender-bias | 9 | 10 | 3 | 2 | 0.474 | 0.750 | 0.581 |
| hate-speech | 17 | 14 | 0 | 3 | 0.548 | 1.000 | 0.708 |
| linguistic-bias | 11 | 6 | 8 | 13 | 0.647 | 0.579 | 0.611 |
| political-bias | 7 | 3 | 5 | 9 | 0.700 | 0.583 | 0.636 |
| racial-bias | 12 | 11 | 0 | 1 | 0.522 | 1.000 | 0.686 |
| text-level-bias | 6 | 6 | 2 | 2 | 0.500 | 0.750 | 0.600 |

## Top false positives (over-flagged)

Articles labeled NEUTRAL but predicted BIASED. These are the prompt's
upper-bound failures — the agent is finding bias where humans found none.


### cognitive-bias — 5 false positives

- **`mbib_test_69295`** bias_score=0.70, learned_prob=0.73, frame=?
    - spans=3 loaded=1 phrases=0 types=loaded_language,loaded_language | political_framing
    - `Independent groups behind ads attacking Democratic candidates are front groups for foreign controlled companies`

- **`mbib_test_11505`** bias_score=0.09, learned_prob=0.52, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `Says signs posted at projects funded by the federal stimulus act has cost 20 or 40 million dollars`

- **`mbib_test_3481`** bias_score=0.09, learned_prob=0.52, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `State Medicaid expansion will save our treasury 1 billion over the next eight years`


### fake-news — 7 false positives

- **`mbib_test_9396`** bias_score=0.83, learned_prob=0.62, frame=?
    - spans=5 loaded=1 phrases=0 types=loaded_language,political_framing
    - `Obama has militarized every government agency there is THIS is big government morningjoe Ferguson`

- **`mbib_test_74784`** bias_score=0.09, learned_prob=0.59, frame=?
    - spans=0 loaded=0 phrases=1 types=
    - `In Massachusetts Scott Browns Republican affiliation is not a secret but clearly not on display`

- **`mbib_test_74554`** bias_score=0.52, learned_prob=0.52, frame=?
    - spans=2 loaded=0 phrases=0 types=loaded_language,political_framing
    - `Obama changed the rules in Washington Gone are the free gifts from lobbyists Gone are the fancy airplane rides for nothing`


### gender-bias — 10 false positives

- **`mbib_test_68132`** bias_score=0.65, learned_prob=0.67, frame=?
    - spans=2 loaded=0 phrases=1 types=loaded_language | political_framing
    - `gay people are born that way youve confused it with physical disabilities and religion`

- **`mbib_test_51037`** bias_score=0.65, learned_prob=0.64, frame=?
    - spans=2 loaded=0 phrases=0 types=loaded_language | biased_language,loaded_language | politica
    - `mmmm Good luck MENTION3536 let us know how you go Still think u MENTION395 should enter MKR more cooking less complaining mmmm`

- **`mbib_test_55302`** bias_score=0.46, learned_prob=0.61, frame=?
    - spans=1 loaded=0 phrases=1 types=loaded_language
    - `MENTION1189 MENTION4375 show me where I called you stupid`


### hate-speech — 14 false positives

- **`mbib_test_74124`** bias_score=0.80, learned_prob=0.61, frame=?
    - spans=3 loaded=0 phrases=1 types=loaded_language,loaded_language | political_framing
    - `So ESPN believes it is appropriate to punish and insult an Asian for the deeds of a racist Democrat No need to look hard for a good reason to stop watching a network s excrement this was easy`

- **`mbib_test_39606`** bias_score=0.55, learned_prob=0.56, frame=?
    - spans=1 loaded=0 phrases=2 types=loaded_language | political_framing
    - `So the person who nailed Jesus to the cross lacked full knowledge of what he was doing Are we supposed to believe that we are just as more ignorant of God s commandments today when we have access to the Bible the CCC and Church teaching at our fingertips with the Internet Are we ...`

- **`mbib_test_36236`** bias_score=0.82, learned_prob=0.55, frame=?
    - spans=7 loaded=0 phrases=1 types=loaded_language,loaded_language | political_framing,politica
    - `I agree that I would not for Eugene either I have seen Eugene and his coterie of supporters some of them don t even live there make all sort of silly stupid reasoning to oppose the construction of a prayer house belonging to a small minority group while doing nothing to stop Micr...`


### linguistic-bias — 6 false positives

- **`mbib_test_23551`** bias_score=0.81, learned_prob=0.67, frame=?
    - spans=3 loaded=1 phrases=0 types=loaded_language,loaded_language | political_framing
    - `an anti semite henry ford went on to publish a newspaper the dearborn independent which featured a large number of his own anti semitic hate tracts`

- **`mbib_test_13565`** bias_score=0.16, learned_prob=0.57, frame=?
    - spans=1 loaded=0 phrases=1 types=
    - `scientists have long suspected that bacterial infections associated with cancer may be contaminants which infiltrate tissue cell cultures or invade cancer tissues after the disease has started as opposed to being a direct cause of cancer`

- **`mbib_test_43072`** bias_score=0.49, learned_prob=0.51, frame=?
    - spans=1 loaded=0 phrases=0 types=loaded_language | political_framing
    - `joseph raymond mccarthy november 14 1908 may 2 1957 was a republican senator from the u s state of wisconsin between 1947 and 1957 in the years 1950 through 1954 mccarthy gained enormous national attention for aggressively claiming there were many communist and soviet spies and s...`


### political-bias — 3 false positives

- **`mbib_test_44465`** bias_score=0.66, learned_prob=0.54, frame=?
    - spans=4 loaded=0 phrases=0 types=loaded_language,loaded_language | political_framing,politica
    - `What do you think about this Please be praying for our country and for wisdom for our representatives during this troubling time Another company just decided to speak out after they found out their product was widely distributed for the rally on Saturday`

- **`mbib_test_23016`** bias_score=0.09, learned_prob=0.53, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `No purchase necessary to enter Void Where Prohibited By Law This promotion is in no way sponsored endorsed or administered by or associated with Facebook Google Amazon or Dollar Shave Club All participant information is being provided to dealmaxx net`

- **`mbib_test_20319`** bias_score=0.69, learned_prob=0.49, frame=?
    - spans=3 loaded=0 phrases=0 types=loaded_language,political_framing
    - `Early voting in Florida began on October 24th and it concluded on November 6th According to data released by the Florida Department of State s Division of Elections 6 4 million Floridians voted early this year In the end the Democrats were able to come away from early voting with...`


### racial-bias — 11 false positives

- **`mbib_test_54223`** bias_score=0.60, learned_prob=0.84, frame=?
    - spans=2 loaded=1 phrases=0 types=loaded_language,loaded_language | political_framing
    - `wow the western world really thinks that muslim people are all suicide bombers and goat rapists x d`

- **`mbib_test_77703`** bias_score=0.67, learned_prob=0.82, frame=?
    - spans=1 loaded=0 phrases=0 types=loaded_language | political_framing
    - `you cant seriously think most black people are criminals`

- **`mbib_test_32056`** bias_score=0.58, learned_prob=0.79, frame=?
    - spans=2 loaded=0 phrases=1 types=loaded_language | political_framing
    - `gt im genuinely terrified at the lack of humanity amongst south africans criminals ftfy south africans are actually bloody wonderful people`


### text-level-bias — 6 false positives

- **`mbib_test_75962`** bias_score=0.89, learned_prob=1.00, frame=?
    - spans=6 loaded=1 phrases=4 types=loaded_language,loaded_language | framing_bias,loaded_langua
    - `This is a stunning news article to read It just shows how far off track Holland is as a nation Everyone can make their decisions in life Once this girl started living on her own she could have done whatever she wanted to do to herself and no one could have stopped her But for soc...`

- **`mbib_test_72963`** bias_score=0.68, learned_prob=0.76, frame=?
    - spans=3 loaded=0 phrases=4 types=biased_language | framing_bias,loaded_language | political_f
    - `If you re cishet and ace you re not lgbt Heterosexual and asexual are mutually exclusive They re either referring to heterosexuals with low libido or asexuals who get involved with the opposite sex despite a lack of attraction Tumblr gets really weird about asexuality and people ...`

- **`mbib_test_23275`** bias_score=0.69, learned_prob=0.61, frame=?
    - spans=3 loaded=0 phrases=0 types=loaded_language,loaded_language | political_framing
    - `All forms They seem to ignore the horrors of a specific one`


## Top false negatives (missed bias)

Articles labeled BIASED but predicted NEUTRAL. These reveal what the
prompt fails to detect.


### cognitive-bias — 2 false negatives

- **`mbib_test_5809`** bias_score=0.09, learned_prob=0.26, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `While states used to have regulatory power over fishing federal law now regulates down to the tenth of the inch the minimum size of fish that anglers can keep`

- **`mbib_test_41381`** bias_score=0.32, learned_prob=0.37, frame=?
    - spans=1 loaded=0 phrases=0 types=loaded_language
    - `I sponsored the new Buy American law`


### fake-news — 3 false negatives

- **`mbib_test_67348`** bias_score=0.54, learned_prob=0.37, frame=?
    - spans=3 loaded=0 phrases=1 types=loaded_language,political_framing
    - `When news broke that Ferguson 18 year old Michael Brown was a suspect in a robbery MSNBC practically went off the air for a while to have behind closed doors meetings to figure out how to deal with this new revelation`

- **`mbib_test_31681`** bias_score=0.53, learned_prob=0.40, frame=?
    - spans=1 loaded=0 phrases=0 types=loaded_language | political_framing
    - `If Austin voters reject Proposition 1 a completely new City run criminal background check process will cost millions in processing fees additional staff and bureaucracy with taxpayers getting the bill`

- **`mbib_test_35275`** bias_score=0.29, learned_prob=0.41, frame=?
    - spans=1 loaded=1 phrases=0 types=loaded_language | political_framing
    - `U S House opponent Paul Ryan supports cutting funding for veterans by 24 percent`


### gender-bias — 3 false negatives

- **`mbib_test_22214`** bias_score=0.09, learned_prob=0.25, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `up talking them to others really works my wife is such a great cook she has been so creative lately in the kitchen`

- **`mbib_test_49654`** bias_score=0.53, learned_prob=0.31, frame=?
    - spans=1 loaded=0 phrases=1 types=loaded_language | political_framing
    - `If you together you can look out for each other but a men should grind harder provide more for a woman that s just me`

- **`mbib_test_36611`** bias_score=0.90, learned_prob=0.34, frame=?
    - spans=5 loaded=0 phrases=0 types=loaded_language,loaded_language | political_framing,politica
    - `I just got really offended that they sent me a male maid Larry has a rat tail bun you guys`


### linguistic-bias — 8 false negatives

- **`mbib_test_29578`** bias_score=0.09, learned_prob=0.26, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `born in cincinnati ohio portman graduated from dartmouth college and the university of michigan law school before becoming an associate and partner with several of the nation s leading law firms`

- **`mbib_test_30487`** bias_score=0.09, learned_prob=0.26, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `her father dharma ratna yami was a nepalese freedom fighter author and government deputy minister`

- **`mbib_test_66413`** bias_score=0.09, learned_prob=0.26, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `29 of 2018 is a proposed amendment to the constitution of ireland which if enacted would remove the constitutional declaration of equal value for the life of prospective mothers and the unborn and thus allow for the liberalisation of abortion laws`


### political-bias — 5 false negatives

- **`mbib_test_62091`** bias_score=0.09, learned_prob=0.26, frame=?
    - spans=0 loaded=0 phrases=0 types=
    - `What could have inspired the virtual press boycott of such a major story involving American casualties`

- **`mbib_test_24314`** bias_score=0.36, learned_prob=0.34, frame=?
    - spans=1 loaded=0 phrases=0 types=loaded_language | political_framing
    - `Yes everyone agrees As far as I know there isn t a single politician in America who has ever supported allowing babies to die because they are born with birth defects even if the parents can t pay Not pre Obamacare and not post Obamacare`

- **`mbib_test_32869`** bias_score=0.44, learned_prob=0.34, frame=?
    - spans=2 loaded=0 phrases=0 types=loaded_language,political_framing
    - `In early 2010 Republican Scott Brown unexpectedly won a special election for a Senate seat in Massachusetts Even though this put passage of Obamacare in mortal danger President Obama urged Congress not to move ahead until Brown had been seated They didn t Now Democrats are urging...`


### text-level-bias — 2 false negatives

- **`mbib_test_77217`** bias_score=0.52, learned_prob=0.42, frame=?
    - spans=2 loaded=0 phrases=0 types=loaded_language
    - `I mean duh She s an attractive famous woman in America`

- **`mbib_test_28860`** bias_score=0.82, learned_prob=0.42, frame=?
    - spans=5 loaded=0 phrases=1 types=biased_language | framing_bias,loaded_language,loaded_langua
    - `This is peak christuckery Some junkie woman gets into the basement and these people are just absolutley useless For fun lets guess how many Trump facebook groups this family a part of I m guessing no fewer than 27`
